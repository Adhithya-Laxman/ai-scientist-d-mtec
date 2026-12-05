"""Bounded, human-authorized preparation recovery with isolated source validation."""
import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import traceback

from ai_scientist import PipelineError
from ai_scientist.autograding import ReferenceMismatch, freeze_rubric
from ai_scientist.preparation import prepare_document
from ai_scientist.pipeline import Pipeline, _packet, _checkpoint, _strict_json
from ai_scientist import pipeline_prompts as prompts
from ai_scientist.storage import file_hash, fingerprint, read_json, write_json, require_private
from .run import _code

SOURCE_CHECK = '''[TASK:question-source-check]
Inspect ONLY the supplied QUESTIONS document. No reference solutions are supplied.
Check whether it contains supplied correct answers, marked correct choices, an answer
key or worked solutions. Empty answer spaces, instructions and ordinary unmarked
multiple-choice distractors are not supplied answers. Do not guess when uncertain.
Classify every physical PDF page exactly once, including instruction pages as
question_pages. Return only JSON with questions_only (boolean), question_pages,
answer_pages, mixed_pages and uncertain_pages (arrays of one-based page numbers).
Set questions_only true only if all pages are question_pages. Do not quote content.
'''


def validate_source_check(value, pages):
    groups = ('question_pages','answer_pages','mixed_pages','uncertain_pages')
    if (not isinstance(value,dict) or set(value) != {'questions_only',*groups}
            or type(value['questions_only']) is not bool
            or any(not isinstance(value[k],list) or any(type(n) is not int for n in value[k]) for k in groups)):
        raise PipelineError('Invalid isolated source check.')
    numbers = [n for k in groups for n in value[k]]
    if sorted(numbers) != list(range(1,pages+1)) or value['questions_only'] != (len(value['question_pages']) == pages):
        raise PipelineError('Source check must classify every page exactly once.')
    return value


def saved_text(repo, parent, document, author):
    """Reuse original successful OCR identities without writing into the parent."""
    pages, page_texts, uncertainty = [], [], []
    for page in document.metadata['pages']:
        text = page['text']
        if page['needs_ocr']:
            digest = fingerprint([document.metadata['fingerprint'],page['number'],'literal-transcription'])
            run = 'pipe-'+fingerprint(dict(pipeline=parent.name,name='transcribe',paper=digest,model=author,prompt=prompts.OCR))[:64]
            call = read_json(parent/'calls'/(run+'.json'))
            record = read_json(repo/'results'/run/'jobs'/(call['job_id']+'.json'))
            if call['status'] != 'success' or record['status'] != 'success':
                raise PipelineError('Recovery requires the preserved successful page transcription.')
            value = _strict_json(record['answer_markdown']);text = value['markdown']
            uncertainty.extend(dict(role=document.metadata['role'],page=page['number'],region=x) for x in value['uncertain_regions'])
        pages.append(f"## Page {page['number']}\n\n{text}");page_texts.append(pages[-1])
    return '\n\n---\n\n'.join(pages),page_texts,uncertainty


async def recover(repo, run_id, parent_id, execution, *, clean_questions=None):
    repo=Path(repo).resolve();parent=repo/'results/pipelines'/parent_id
    root=repo/'results/pipelines'/run_id;require_private(repo,[root]);root.mkdir(parents=True,exist_ok=True)
    old=read_json(parent/'config.json')
    if not any(p['status']=='failed' for p in read_json(parent/'status.json')['papers']):
        raise PipelineError('Preserve successful preparation; recovery requires a failed parent.')
    if len(old['explicit']) != 1:
        raise PipelineError('Source recovery requires exactly one frozen explicit paper pair.')
    sources=dict(next(iter(old['explicit'].values())))
    original_question=sources['questions']
    if clean_questions:
        clean_questions=Path(clean_questions).resolve();require_private(repo,[clean_questions])
        sources['questions']=str(clean_questions.relative_to(repo))
    if any(file_hash(repo/n) != h for n,h in old['sources'].items()):
        raise PipelineError('The original preparation sources changed.')
    config=deepcopy(old)
    if clean_questions:
        config['sources'].pop(original_question,None)
        config['sources'][sources['questions']]=file_hash(clean_questions)
        config['explicit']={sources['questions']:sources}
    config['preparation_recovery']=dict(parent=parent_id,parent_config_sha256=file_hash(parent/'config.json'),
        parent_status_sha256=file_hash(parent/'status.json'),source_check=fingerprint(SOURCE_CHECK),code=_code())
    if (root/'config.json').exists() and read_json(root/'config.json') != config:
        raise PipelineError('Preparation recovery identity changed.')
    write_json(root/'config.json',config)
    def publish(stage,status='running',**counts):
        write_json(root/'recovery-status.json',dict(stage=stage,status=status,updated_at=datetime.now(timezone.utc).isoformat(),**counts))
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            publish('reuse_saved_transcriptions')
            pipeline=Pipeline(repo,root,old['models'],repo.parent/'command_line_scoring',execution,old['limits'],None,
                old['author'],old['judge'],old['schema_attempts'])
            docs={};texts={};page_texts={};uncertainty=[]
            for role,name in sources.items():
                docs[role]=prepare_document(repo/name,repo,role=role)
                if role=='questions' and clean_questions:
                    texts[role],issues,page_texts[role]=await pipeline.text(docs[role])
                else:
                    texts[role],page_texts[role],issues=saved_text(repo,parent,docs[role],old['author'])
                uncertainty.extend(issues)
            publish('isolated_question_source_check',ocr_calls_replayed=0)
            source=repo/sources['questions'];pages=len(docs['questions'].metadata['pages'])
            check=await pipeline.call(source,_packet([('questions',docs['questions'],texts['questions'])]),old['author'],
                'question-source-check',SOURCE_CHECK,lambda v:validate_source_check(v,pages))
            write_json(root/'source-check.json',check)
            if not check['questions_only']:
                raise ReferenceMismatch('Isolated question-source verification did not establish a clean question paper.')
            publish('rubric_authoring',ocr_calls_replayed=0,verified_question_pages=pages)
            paper_id=fingerprint(str(source.relative_to(repo)))[:24];paper_dir=root/'papers'/paper_id
            paper_dir.mkdir(parents=True,exist_ok=True)
            def validate(draft):
                if draft.get('questions_only') is not True:
                    raise ReferenceMismatch('The new grading author did not confirm a clean question source.')
                return freeze_rubric(repo,paper_dir/'rubric',paper_id,draft,provided='rubrics' in docs,
                    pages={role:len(doc.metadata['pages']) for role,doc in docs.items()},toolkit=repo.parent/'command_line_scoring')
            prompt=prompts.RUBRIC+'\nRole boundary: questions_only applies exclusively to SOURCE QUESTIONS and its image range. SOURCE SOLUTIONS is expected to contain answers; its answers do not contaminate SOURCE QUESTIONS. Independently reject any supplied answers actually printed in SOURCE QUESTIONS.\n'
            guide=await pipeline.call(source,_packet([(role,doc,texts[role]) for role,doc in docs.items()]),old['author'],'rubric',prompt,validate)
            value=dict(course=source.relative_to(repo/'data/organized/questions').parts[0],
                documents={role:dict(source=str(doc.source.relative_to(repo)),fingerprint=doc.metadata['fingerprint']) for role,doc in docs.items()},
                texts=texts,page_texts=page_texts,uncertainty=uncertainty,rubric_source=guide['rubric_source'],
                guide_sha256=file_hash(paper_dir/'rubric/grading.json'),
                grading_artifacts={n:file_hash(paper_dir/'rubric'/n) for n in ['grading.json','exam_config.json','rubric_manifest.json']})
            _checkpoint(repo,paper_dir/'preprocessed.json',value)
            publish('finished','complete',ocr_calls_replayed=0,verified_question_pages=pages)
            write_json(root/'completion.json',dict(config_sha256=file_hash(root/'config.json'),artifacts={
                str(p.relative_to(root)):file_hash(p) for p in [root/'source-check.json',root/'recovery-status.json',paper_dir/'preprocessed.json',*list((paper_dir/'rubric').glob('*.json'))]}))
            return root
        except BaseException as error:
            (root/'worker-error.log').write_text(traceback.format_exc())
            publish('stopped','failed',error_category=type(error).__name__)
            raise


def main():
    from ai_scientist.cli import _api_keys
    from ai_scientist.runner import RunOptions
    from ai_scientist.streaming_transport import SSEChatTransport
    from ai_scientist.scoring import _identifier
    from .optimizer_command import StudyExecution
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--run-id',required=True);parser.add_argument('--parent',required=True);args=parser.parse_args()
    _identifier(args.run_id);_identifier(args.parent);repo=args.repo.resolve()
    from .run import TRACING
    if any(os.environ.get(k,'').lower() in {'1','true','yes'} for k in TRACING):
        raise PipelineError('Disable external tracing.')
    root=repo/'results/pipelines'/args.run_id;require_private(repo,[root]);root.mkdir(parents=True,exist_ok=True)
    write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])))
    async def start():
        keys=_api_keys(repo,3)
        async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=RunOptions(concurrency=29,requests_per_minute=15,
                max_attempts=1,request_timeout=600,remote_tokenizer=True,provider_budget_fallback=True),credential_rates=[15,15,15],
                rate_limit_dir=repo/'data/rag/rate_limits',transport=SSEChatTransport()) as execution:
            await recover(repo,args.run_id,args.parent,execution)
    asyncio.run(start())


if __name__=='__main__':main()
