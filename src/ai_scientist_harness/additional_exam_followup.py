"""Wait for both repaired courses and verified Paper14, then run selected exams once."""
import argparse
import asyncio
import fcntl
import os
from pathlib import Path
import shutil
from datetime import datetime,timezone
import traceback

from ai_scientist import PipelineError
from ai_scientist.storage import read_json,write_json,file_hash,fingerprint,require_private
from .additional_courses import prepare_manifest
from .pilot_queue import prepare_queue,run_queue
from .optimizer_course import export_shortlist
from .question_source_cleaning import validate_verification
from .run import _code,TRACING


def exited(root):
    p=read_json(root/'process.json');proc=Path('/proc')/str(p['pid'])/'stat'
    return not(proc.exists() and int(proc.read_text().rsplit(')',1)[1].split()[19])==p['process_start_ticks'])


def gates(repo,coaching,preparation):
    courses=read_json(coaching/'coaching-status.json')
    prep=read_json(preparation/'cleaning-status.json') if (preparation/'cleaning-status.json').exists() else {}
    if courses['status']=='failed' or prep.get('status')=='failed':
        raise PipelineError('A required repaired course or source-cleaning stage failed; no pilot launched.')
    if courses['status']!='complete' or prep.get('status')!='complete' or not exited(coaching) or not exited(preparation):
        return False
    proof=read_json(preparation/'completion.json')
    prepared=list(preparation.glob('papers/*/preprocessed.json'))
    if len(prepared)!=1:raise PipelineError('Require one completed recovered paper.')
    required={'source-check.json','recovery-status.json',str(prepared[0].relative_to(preparation))}
    if (not required<=set(proof['artifacts']) or proof['config_sha256']!=file_hash(preparation/'config.json')
            or any(file_hash(preparation/n)!=h for n,h in proof['artifacts'].items())):
        raise PipelineError('The recovered preparation failed completion integrity checks.')
    validate_verification(read_json(preparation/'preservation-verification.json'))
    if read_json(preparation/'source-check.json')['questions_only'] is not True:
        raise PipelineError('The recovered question source did not pass isolated validation.')
    return True


async def follow(repo,root,coaching,preparation,execution,*,fallback=None,papers=None,sleep=asyncio.sleep):
    def publish(stage,status='waiting'):
        write_json(root/'status.json',dict(status=status,stage=stage,updated_at=datetime.now(timezone.utc).isoformat()))
    try:
        publish('waiting_for_both_courses_and_verified_paper14')
        while True:
            if fallback and (preparation/'cleaning-status.json').exists() and read_json(preparation/'cleaning-status.json')['status']=='failed':
                preparation=fallback;fallback=None
            if gates(repo,coaching,preparation):break
            await sleep(30)
        publish('freeze_selected_exam_mapping','running')
        selection=read_json(coaching/'selection.json');original=read_json(root/'selection-original.json')
        if selection!=original:raise PipelineError('The original eight-paper source selection changed.')
        entry=next(p for p in selection['papers'] if p['number']==14)
        derivation=read_json(preparation/'derivation.json')
        if derivation['original_sha256']!=file_hash(repo/entry['sources']['questions']):
            raise PipelineError('The recovered source belongs to another original paper.')
        if file_hash(repo/derivation['cleaned_path'])!=derivation['cleaned_sha256']:
            raise PipelineError('The verified clean question source changed.')
        prepared=list(preparation.glob('papers/*/preprocessed.json'))
        if len(prepared)!=1:raise PipelineError('Require exactly one recovered Paper14 preparation.')
        entry['sources']['questions']=derivation['cleaned_path']
        entry.update(prepared=str(prepared[0].relative_to(repo)),config=str((preparation/'config.json').relative_to(repo)))
        for name in [entry['prepared'],entry['config'],derivation['cleaned_path']]:selection['pins'][name]=file_hash(repo/name)
        write_json(root/'selection.json',selection)
        manifest=await prepare_manifest(repo,root,execution)
        runs={}
        for ordinal,course in enumerate(manifest['courses'],1):
            run=coaching.name+'-course-'+fingerprint(course['id'])[:12]
            selected=export_shortlist(repo,run,has_context=course['has_context'])
            if selected['shortlist'][0]['policy']['review']:raise PipelineError('Critique/review policy is outside this scope.')
            runs[str(ordinal)]=run
        manifest['selected_course_runs']=runs
        frozen=repo/'results/optimizers'/root.name/'runtime/manifest.json'
        write_json(frozen,manifest)
        write_json(root/'admission-proof.json',dict(coaching_config_sha256=file_hash(coaching/'config.json'),
            coaching_status_sha256=file_hash(coaching/'coaching-status.json'),
            preparation_completion_sha256=file_hash(preparation/'completion.json'),
            derivation_sha256=file_hash(preparation/'derivation.json'),manifest_sha256=file_hash(frozen)))
        choices=[(p['number'],i,0,'selected') for i,c in enumerate(manifest['courses'],1) for p in c['papers'] if papers is None or p['number'] in papers]
        if [n for n,_,_,_ in choices]!=(papers or list(range(11,19))):raise PipelineError('Preserve the exact Paper11–18 sequence.')
        queue_id=root.name+'-exams';queue=repo/'results/optimizer-pilot-queues'/queue_id
        if not (queue/'plan.json').exists():prepare_queue(repo,root.name,queue_id,choices,qdrant_url='http://172.18.0.2:6333')
        publish('selected_exam_sequence','running');await run_queue(repo,queue_id,execution)
        publish('finished','complete')
    except BaseException as error:
        (root/'worker-error.log').write_text(traceback.format_exc());publish('stopped','failed');raise


async def follow_ready_prefix(repo,root,coaching,preparation,execution,*,sleep=asyncio.sleep):
    """Keep the order, but validate Paper14 only when the sequence reaches it."""
    def publish(stage,status='waiting',**fields):
        write_json(root/'status.json',dict(status=status,stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**fields))
    publish('waiting_for_both_course_selections')
    while True:
        state=read_json(coaching/'coaching-status.json')
        if state['status']=='failed':raise PipelineError('A required course selection failed.')
        if state['status']=='complete' and exited(coaching):break
        await sleep(30)
    while (root/'prefix-preflight.pending.json').exists() and not (root/'prefix-preflight.json').exists():
        publish('waiting_for_local_retrieval_preparation')
        await sleep(30)
    original=read_json(root/'selection-original.json')
    if original!=read_json(coaching/'selection.json'):raise PipelineError('The original exam source selection changed.')
    prefix=root/'ready-prefix';prefix.mkdir(exist_ok=True)
    if not (prefix/'selection.json').exists():write_json(prefix/'selection.json',original)
    manifest=await prepare_manifest(repo,prefix,execution,defer_paper14=True)
    runs={}
    for ordinal,course in enumerate(manifest['courses'],1):
        run=coaching.name+'-course-'+fingerprint(course['id'])[:12]
        selected=export_shortlist(repo,run,has_context=course['has_context'])
        if selected['shortlist'][0]['policy']['review']:raise PipelineError('Review is outside the authorized exam scope.')
        runs[str(ordinal)]=run
    manifest['selected_course_runs']=runs
    prefix_parent=root.name+'-ready-prefix'
    frozen=repo/'results/optimizers'/prefix_parent/'runtime/manifest.json';write_json(frozen,manifest)
    choices=[(p['number'],i,0,'selected') for i,c in enumerate(manifest['courses'],1) for p in c['papers'] if p['number']<14]
    if [n for n,_,_,_ in choices]!=[11,12,13]:raise PipelineError('The ready prefix must remain Papers11,12,13.')
    queue_id=root.name+'-prefix';queue=repo/'results/optimizer-pilot-queues'/queue_id
    if not (queue/'plan.json').exists():prepare_queue(repo,prefix_parent,queue_id,choices,qdrant_url='http://172.18.0.2:6333')
    publish('selected_exam_prefix','running',queue_id=queue_id)
    await run_queue(repo,queue_id,execution)
    if read_json(queue/'status.json')['status']!='complete':raise PipelineError('A ready-prefix paper failed; preserve the stopped sequence.')
    # Do not infer approval from a rejected cleaning draft or replay preparation.
    while True:
        publish('waiting_for_verified_paper14',completed_prefix=[11,12,13])
        state=read_json(preparation/'cleaning-status.json')
        if state['status']=='complete' and gates(repo,coaching,preparation):break
        await sleep(30)
    await follow(repo,root,coaching,preparation,execution,papers=list(range(14,19)),sleep=sleep)


def main():
    from ai_scientist.cli import _api_keys
    from ai_scientist.runner import RunOptions
    from ai_scientist.streaming_transport import SSEChatTransport
    from ai_scientist.scoring import _identifier
    from .optimizer_command import StudyExecution
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True)
    for name in ['run-id','coaching','preparation']:p.add_argument('--'+name,required=True)
    p.add_argument('--fallback-preparation');p.add_argument('--start-ready-prefix',action='store_true')
    a=p.parse_args();repo=a.repo.resolve()
    for n in [a.run_id,a.coaching,a.preparation]:_identifier(n)
    if a.fallback_preparation:_identifier(a.fallback_preparation)
    if any(os.environ.get(k,'').lower() in {'1','true','yes'} for k in TRACING):raise PipelineError('Disable external tracing.')
    root=repo/'results/optimizer-course-followups'/a.run_id;coaching=repo/'results/optimizer-course-followups'/a.coaching;prep=repo/'results/pipelines'/a.preparation
    require_private(repo,[root]);root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])))
        config=dict(coaching=a.coaching,preparation=a.preparation,coaching_config_sha256=file_hash(coaching/'config.json'),
            selection_sha256=file_hash(coaching/'selection.json'),code=_code(),fallback_preparation=a.fallback_preparation,
            start_ready_prefix=a.start_ready_prefix)
        if (root/'parent-lineage.json').exists():config['parent_lineage_sha256']=file_hash(root/'parent-lineage.json')
        if (root/'config.json').exists() and read_json(root/'config.json')!=config:raise PipelineError('The selected exam follow-up changed.')
        write_json(root/'config.json',config)
        if not (root/'selection-original.json').exists():shutil.copyfile(coaching/'selection.json',root/'selection-original.json')
        async def start():
            keys=_api_keys(repo,3)
            async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=RunOptions(concurrency=29,requests_per_minute=15,
                    max_attempts=1,request_timeout=600,remote_tokenizer=True,provider_budget_fallback=True),credential_rates=[15,15,15],
                    rate_limit_dir=repo/'data/rag/rate_limits',transport=SSEChatTransport()) as execution:
                try:
                    if a.start_ready_prefix:
                        await follow_ready_prefix(repo,root,coaching,prep,execution)
                    else:
                        await follow(repo,root,coaching,prep,execution,fallback=repo/'results/pipelines'/a.fallback_preparation if a.fallback_preparation else None)
                except BaseException:
                    (root/'worker-error.log').write_text(traceback.format_exc())
                    write_json(root/'status.json',dict(status='failed',stage='stopped',updated_at=datetime.now(timezone.utc).isoformat()))
                    raise
        asyncio.run(start())


if __name__=='__main__':main()
