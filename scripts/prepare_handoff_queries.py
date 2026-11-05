#!/usr/bin/env python3
"""Freeze literal question queries and both query-vector spaces for an authorized handoff."""
import argparse
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.pipeline import Pipeline, _checkpoint
from ai_scientist.preparation import prepare_document
from ai_scientist.progress import progress_log
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from ai_scientist_harness.hybrid_rag import vector_client
from ai_scientist_harness.query_vectors import query_vectors
from ai_scientist_harness.run import _code, parent_papers
from ai_scientist_harness.stage import _retrieval_queries
from scripts.run_cached_harness_matrix import frozen_encoder, preflight


def selected(repo, plan):
    jobs = [p for p in plan['papers'] if p['ready']]
    for job in jobs:
        directory = repo/'results/pipelines'/job['parent']
        if file_hash(directory/'config.json') != job['parent_config_sha256']:
            raise PipelineError('Frozen handoff parent changed.')
        paper = directory/'papers'/job['paper_id']
        if file_hash(paper/'preprocessed.json') != job['preprocessed_sha256'] or file_hash(paper/'rubric/grading.json') != job['rubric_sha256']:
            raise PipelineError('Frozen handoff preparation changed.')
    return jobs


def question_input(repo, job):
    parent = repo/'results/pipelines'/job['parent']
    config = read_json(parent/'config.json')
    source = parent_papers(repo,config)[job['parent_local_paper']-1]
    paper_dir = parent/'papers'/job['paper_id']
    prepared = _checkpoint(repo,paper_dir/'preprocessed.json')
    record = prepared['documents']['questions']
    key = fingerprint({'source':file_hash(source),'role':'questions','version':1})
    if not (repo/'data/pipeline/prepared'/key/'metadata.json').is_file():
        raise PipelineError('Saved page preparation is missing; this task does not convert documents.')
    document = prepare_document(source,repo,role='questions')
    if document.metadata['fingerprint'] != record['fingerprint']:
        raise PipelineError('Saved question preparation changed.')
    question = document.as_paper(markdown=prepared['texts']['questions'])
    question = replace(question,fingerprint=fingerprint([question.fingerprint,question.markdown,prepared['guide_sha256']]))
    ids = {q['id'] for q in read_json(paper_dir/'rubric/grading.json')['questions']}
    return config,source,question,ids


def saved_queries(repo, question, ids):
    key=fingerprint([question.fingerprint,sorted(ids),'literal-queries-v1'])
    path=repo/'data/rag/queries'/(key+'.json')
    value=_checkpoint(repo,path)
    if {q['id'] for q in value['questions']} != ids:
        raise PipelineError('Saved literal queries have different question IDs.')
    return [q['query'] for q in value['questions']]


async def run(args):
    repo=args.repo.resolve();_identifier(args.run_id)
    plan=read_json(args.plan);jobs=selected(repo,plan)
    root=repo/'results/diagnostics'/args.run_id
    require_private(repo,[root/'config.json',root/'status.json'])
    root.mkdir(parents=True,exist_ok=True)
    encoder=frozen_encoder(repo)
    config={'schema_version':1,'jobs':jobs,'plan_sha256':file_hash(args.plan),'code':_code(),
            'script_sha256':file_hash(Path(__file__)),'users':args.api_key_count,
            'encoder':encoder.descriptor,'protocol':'literal-queries-v1-frozen-text-and-visual-query-vectors'}
    if (root/'config.json').exists() and read_json(root/'config.json')!=config:
        raise PipelineError('Query preparation changed; choose a new ID.')
    write_json(root/'config.json',config)
    status={'stage':args.stage,'papers':len(jobs),'queries_complete':0,'query_failures':0,
            'vectors_complete':0,'started_at':datetime.now(timezone.utc).isoformat(),'items':[]}
    def publish():
        status['updated_at']=datetime.now(timezone.utc).isoformat();write_json(root/'status.json',status)
    publish()
    parent_config=read_json(repo/'results/pipelines'/jobs[0]['parent']/'config.json')
    options=RunOptions(**parent_config['execution'])
    keys=_api_keys(repo,args.api_key_count)
    async with Execution(keys[0],api_keys=keys[1:],options=options,rate_limit_dir=repo/'data/rag/rate_limits') as execution:
        if args.stage in {'queries','all'}:
            semaphore=asyncio.Semaphore(3)
            async def prepare(job):
                async with semaphore:
                    try:
                        cfg,source,question,ids=question_input(repo,job)
                        directory=root/('paper'+str(job['global_paper']))
                        directory.mkdir(exist_ok=True)
                        pipeline=Pipeline(repo,directory,cfg['models'],repo.parent/'command_line_scoring',execution,
                                          cfg['limits'],None,cfg['author'],cfg['judge'],cfg['schema_attempts'])
                        with progress_log(directory/'progress.log'):
                            queries=await _retrieval_queries(pipeline,source,question,ids)
                        status['queries_complete']+=1
                        status['items'].append({'global_paper':job['global_paper'],'status':'queries_ready','questions':len(queries)})
                    except Exception as error:
                        status['query_failures']+=1
                        status['items'].append({'global_paper':job['global_paper'],'status':'failed','error_category':type(error).__name__})
                    publish()
                    print(json.dumps({k:status[k] for k in ('stage','papers','queries_complete','query_failures')}),flush=True)
            await asyncio.gather(*(prepare(job) for job in jobs))
            if status['query_failures']:
                status['stage']='query_preparation_partial';publish();return 2
            status['stage']='queries_ready';publish()
        if args.stage in {'vectors','all'}:
            # The host scheduler must first reserve the single GPU and stop successor launches.
            if not args.gpu_window_confirmed:
                raise PipelineError('Reserve the single-GPU preparation window before vector generation.')
            from ai_scientist_harness.local_vision import LocalVisualEncoder
            visual=LocalVisualEncoder(revision=encoder.descriptor['revision'],max_pixels=encoder.descriptor['max_pixels'])
            if visual.descriptor!=encoder.descriptor:
                raise PipelineError('Encoder differs from the frozen library.')
            async with vector_client(args.qdrant_url) as vectors:
                for job in jobs:
                    _,_,question,ids=question_input(repo,job)
                    texts=saved_queries(repo,question,ids)
                    status['stage']='query_vectors';status['active_paper']=job['global_paper'];publish()
                    await query_vectors(repo,texts,execution,vectors,visual_encoder=visual)
                    rows=await preflight(repo,[job['parent']],[job['parent_local_paper']],encoder,vectors)
                    if not all(r['query_vectors_ready'] for r in rows):
                        raise PipelineError('Completed query vectors failed GPU-free preflight.')
                    status['vectors_complete']+=1;publish()
                    print(json.dumps({k:status[k] for k in ('stage','papers','vectors_complete')}),flush=True)
            status['stage']='terminal';status.pop('active_paper',None);publish()
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--plan',type=Path,default=Path('results/diagnostics/team-handoff-plan.json'))
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--api-key-count',type=int,default=2)
    parser.add_argument('--stage',choices=['queries','vectors','all'],required=True)
    parser.add_argument('--qdrant-url',default='http://qdrant:6333')
    parser.add_argument('--gpu-window-confirmed',action='store_true')
    args=parser.parse_args()
    try:return asyncio.run(run(args))
    except Exception as error:
        print(json.dumps({'stage':'query_preparation_failed','error_category':type(error).__name__}),flush=True);return 1


if __name__=='__main__':raise SystemExit(main())
