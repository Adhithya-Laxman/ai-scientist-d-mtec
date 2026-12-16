#!/usr/bin/env python3
"""GPU-free matrix runner: frozen visual vectors only; fail before solving on a cache gap."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import uuid

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.pipeline import _checkpoint
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json
from ai_scientist_harness.hybrid_rag import sealed, vector_client, collection_exists, EMBEDDING_MODEL, QUERY_INSTRUCTION
from ai_scientist_harness.library import CourseContextUnavailable, course_collection
from ai_scientist_harness.matrix import execute_matrix, select_combinations
from ai_scientist_harness.run import parent_papers


class MissingVisualCache(RuntimeError):
    pass


class CachedVisualEncoder:
    backend = 'frozen-cache-only'

    def __init__(self, descriptor):
        self.descriptor = descriptor

    def embed_queries(self, queries):
        raise MissingVisualCache('Missing frozen query vector; GPU preparation is required on the owner machine.')

    def embed_images(self, images):
        raise MissingVisualCache('Missing frozen image vector; GPU preparation is required on the owner machine.')


def frozen_encoder(repo):
    choices = {}
    for path in (repo/'data/rag/library_runs').glob('*/status.json'):
        value = read_json(path)
        counts = value.get('counts', {})
        if counts.get('courses_complete') == value.get('total_courses') and counts.get('papers_complete') == value.get('total_papers') and not counts.get('failed'):
            descriptor = value['encoder']
            choices[fingerprint(descriptor)] = descriptor
    if len(choices) != 1:
        raise PipelineError('Select one complete frozen library encoder before running without a GPU.')
    return CachedVisualEncoder(next(iter(choices.values())))


async def preflight(repo, parents, papers, encoder, client):
    """Only saved checkpoints and local vector lookups; no author/model/API-key access."""
    rows = []
    for parent in parents:
        _identifier(parent)
        config = read_json(repo/'results/pipelines'/parent/'config.json')
        sources = parent_papers(repo, config)
        for number in papers or range(1, len(sources)+1):
            if not 1 <= number <= len(sources):
                raise PipelineError('Invalid parent-local paper number.')
            paper_id = fingerprint(str(sources[number-1].relative_to(repo)))[:24]
            directory = repo/'results/pipelines'/parent/'papers'/paper_id
            prepared = _checkpoint(repo, directory/'preprocessed.json')
            if file_hash(directory/'rubric/grading.json') != prepared['guide_sha256']:
                raise PipelineError('Frozen rubric changed.')
            ids = sorted(q['id'] for q in read_json(directory/'rubric/grading.json')['questions'])
            question_fp = fingerprint([prepared['documents']['questions']['fingerprint'],
                                       prepared['texts']['questions'], prepared['guide_sha256']])
            key = fingerprint([question_fp, ids, 'literal-queries-v1'])
            query_path = repo/'data/rag/queries'/(key+'.json')
            row = {'parent_local_paper': number, 'questions': len(ids), 'missing_visual_queries': 0,
                   'missing_text_queries': 0, 'query_preparation_required': not query_path.exists()}
            saved = None
            try:
                manifest, index, _ = course_collection(repo, prepared['course'], config.get('sources', {}).values(), encoder)
                row.update(course_context_available=True, course_index_ready=False, course_vectors_ready=False)
                if index.exists():
                    saved = sealed(index)
                    if saved['sources_sha256'] != file_hash(manifest) or file_hash(repo/saved['base_index']) != saved['base_index_sha256']:
                        raise PipelineError('Frozen course index provenance differs.')
                    if saved.get('visual_collection') and saved.get('visual_encoder') != encoder.descriptor:
                        raise PipelineError('Frozen course encoder differs.')
                    row['course_index_ready'] = saved.get('visual_status') != 'unavailable_text_retrieval_only'
            except CourseContextUnavailable:
                row.update(course_context_available=False, course_index_ready=False, course_vectors_ready=False,
                           rag_unavailable_reason='no_eligible_course_materials')
            spaces = [('text', {'model': EMBEDDING_MODEL, 'instruction': QUERY_INSTRUCTION})]
            if not saved or saved.get('visual_status') != 'disabled' or saved.get('visual_collection'):
                spaces.append(('visual', encoder.descriptor))
            if query_path.exists():
                queries = _checkpoint(repo, query_path)['questions']
                if sorted(q['id'] for q in queries) != ids:
                    raise PipelineError('Saved query preparation has a different question set.')
                for kind, descriptor in spaces:
                    collection = 'rag_queries_'+fingerprint([kind, descriptor])[:24]
                    for query in queries:
                        identity = fingerprint([kind, descriptor, query['query']])
                        point_id = str(uuid.UUID(identity[:32]))
                        response = await client.get(f'/collections/{collection}/points/{point_id}')
                        if response.status_code == 200:
                            if response.json()['result']['payload']['identity'] != identity:
                                raise PipelineError('Frozen query vector identity differs.')
                        elif response.status_code == 404:
                            cache = repo/'data/rag/query_embeddings'/(identity+'.json')
                            if kind == 'text' or not cache.exists():
                                row['missing_'+kind+'_queries'] += 1
                            else:
                                value = sealed(cache)
                                if value['identity'] != identity or value['encoder'] != descriptor:
                                    raise PipelineError('Frozen query cache identity differs.')
                        else:
                            raise PipelineError('Local vector preflight failed.')
            row['query_vectors_ready'] = (not row['query_preparation_required'] and
                                         row['missing_text_queries'] == row['missing_visual_queries'] == 0)
            if row['query_vectors_ready'] and saved:
                row['course_vectors_ready'] = all([await collection_exists(client, saved.get(k))
                                                   for k in ('collection', 'visual_collection')])
            row['gpu_free_ready'] = row['query_vectors_ready'] and row['course_index_ready'] and row['course_vectors_ready']
            rows.append(row)
    return rows


async def run(args):
    repo = args.repo.resolve()
    _identifier(args.run_id)
    combinations = select_combinations(args.combinations)
    encoder = frozen_encoder(repo) if any('rag' in c.split('+') for c in combinations) else None
    jobs = [(args.from_runs, args.papers, args.run_id)]
    if args.plan:
        plan = read_json(args.plan)
        chosen = [p for p in plan['papers'] if p['global_paper'] in args.global_papers and p['ready']]
        if {p['global_paper'] for p in chosen} != set(args.global_papers):
            raise PipelineError('Select only ready papers from the handoff plan.')
        jobs = [([p['parent']], [p['parent_local_paper']], args.run_id+'-paper'+str(p['global_paper'])) for p in chosen]
    if encoder:
        checks = []
        async with vector_client(args.qdrant_url) as client:
            for parents, papers, _ in jobs:
                rows = await preflight(repo,parents,papers,encoder,client)
                print(json.dumps({'stage':'gpu_free_preflight','papers':rows}),flush=True)
                checks.extend(rows)
        # Missing course context is recorded per RAG case; a cache gap remains fatal.
        if not all(r['gpu_free_ready'] or not r['course_context_available'] for r in checks):
            return 2
    if args.preflight:
        return 0
    keys = _api_keys(repo,args.api_key_count)
    terminal = []
    for parents, papers, run_id in jobs:
        settings = dict(read_json(repo/'results/pipelines'/parents[0]/'config.json')['execution'])
        settings.update(concurrency=args.concurrency,requests_per_minute=args.requests_per_minute_per_user,
                        request_timeout=args.request_timeout)
        async with Execution(keys[0],api_keys=keys[1:],options=RunOptions(**settings),rate_limit_dir=repo/'data/rag/rate_limits') as execution:
            _, states = await execute_matrix(repo,run_id,parents,execution=execution,
                toolkit=(repo/args.toolkit).resolve(),combinations=combinations,papers=papers,
                models=args.models,resume=args.resume,recover_from=args.recover_from,harness_c3=args.harness_c3,
                visual_encoder=encoder,qdrant_url=args.qdrant_url)
            terminal.extend(states)
    return 0 if all(s['status']=='complete' for s in terminal) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--run-id',required=True)
    parent = parser.add_mutually_exclusive_group(required=True)
    parent.add_argument('--from-runs',nargs='+')
    parent.add_argument('--plan',type=Path)
    parser.add_argument('--papers',nargs='+',type=int)
    parser.add_argument('--global-papers',nargs='+',type=int)
    parser.add_argument('--combinations',nargs='+',default=['calc+web+rag','calc','web','rag'])
    parser.add_argument('--models',nargs='+',default=['all'],help='subset of the frozen parent model cohort')
    parser.add_argument('--harness-c3',action='store_true',help='use separately recorded C3 literal question targeting')
    parser.add_argument('--api-key-count',type=int,default=1)
    parser.add_argument('--concurrency',type=int,default=30)
    parser.add_argument('--requests-per-minute-per-user',type=float,default=15)
    parser.add_argument('--request-timeout',type=float,default=600)
    parser.add_argument('--qdrant-url',default=os.environ.get('QDRANT_URL','http://localhost:6333'))
    parser.add_argument('--toolkit',type=Path,default=Path('../command_line_scoring'))
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--recover-from')
    parser.add_argument('--preflight',action='store_true')
    args = parser.parse_args()
    if args.plan and (not args.global_papers or args.papers):
        parser.error('--plan requires --global-papers; --papers belongs to --from-runs.')
    if args.recover_from and args.plan and len(args.global_papers)!=1:
        parser.error('Recover one selected paper at a time.')
    try:
        return asyncio.run(run(args))
    except Exception as error:
        print(json.dumps({'stage':'cached_matrix_failed','error_category':type(error).__name__}),flush=True)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
