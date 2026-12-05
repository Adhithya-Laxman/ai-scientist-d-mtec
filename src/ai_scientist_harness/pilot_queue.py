"""Sequential exploratory exam pilots from frozen format-only course candidates."""
import asyncio
import fcntl
import os
import shutil
import traceback
from datetime import datetime,timezone
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash,fingerprint,read_json,write_json,require_private
from ai_scientist.scoring import _identifier
from .course_export import requested_export,validate_export
from .optimizer_course import export_shortlist
from .optimizer_course_command import verify_deployments
from .optimizer_course_resources import prepare_resources
from .optimizer_pilot import run_pilot,verify_pilot_completion
from .run import _code


def prepare_queue(repo,parent_id,queue_id,choices,*,qdrant_url=None):
    """Snapshot completed candidate evidence while unrelated coaching continues."""
    repo=Path(repo).resolve();_identifier(parent_id);_identifier(queue_id)
    root=repo/'results/optimizer-pilot-queues'/queue_id
    require_private(repo,[root]);root.mkdir(parents=True,exist_ok=False)
    manifest_path=repo/'results/optimizers'/parent_id/'runtime/manifest.json'
    manifest=read_json(manifest_path);tasks=[];snapshots={};numbers=[]
    for number,ordinal,index,version in choices:
        course=manifest['courses'][ordinal-1]
        entries=[p for p in course['papers'] if p['number']==number]
        if len(entries)!=1 or number in numbers:raise PipelineError('Choose distinct scoped papers from their own course.')
        numbers.append(number)
        source_id=manifest.get('selected_course_runs',{}).get(str(ordinal),parent_id+'-course-'+fingerprint(course['id'])[:12])
        _identifier(source_id)
        if ordinal not in snapshots:
            frozen_id=queue_id+'-course-'+str(ordinal);destination=repo/'results/optimizers'/frozen_id
            destination.mkdir(parents=True,exist_ok=False)
            source=repo/'results/optimizers'/source_id
            from .optimizer import _read
            if _read(repo,source/'config.json')['spec']['course_id'] != course['id']:
                raise PipelineError('Selected coaching archive belongs to another course.')
            for name in ('config.json','archive.json'):shutil.copyfile(source/name,destination/name)
            for name in ('evaluations','proposals'):
                shutil.copytree(source/name,destination/name,dirs_exist_ok=False) if (source/name).exists() else None
            snapshots[ordinal]=frozen_id
        if version=='selected':
            selected=export_shortlist(repo,snapshots[ordinal])
            export=dict(schema_version=2,optimizer_run_id=snapshots[ordinal],c3=True,has_context=selected['has_context'],
                policy=selected['shortlist'][0]['policy'],selection_sha256=selected['selection_sha256'])
        else:export=requested_export(repo,snapshots[ordinal],index,version)
        if version!='selected' and export['policy']['review']:raise PipelineError('This queue permits format-only candidates without critique.')
        if manifest.get('allow_review') is False and export['policy']['review']:
            raise PipelineError('This scoped queue excludes review policies.')
        workflow=export['policy']['condition']['id']+('-review' if export['policy']['review'] else '-format')
        tasks.append(dict(paper=number,entry=entries[0],export=export,
            pilot_id=f'paper{number}-{queue_id}',workflow=workflow,course=ordinal))
    if not tasks:raise PipelineError('Choose at least one pilot.')
    plan=dict(parent=parent_id,manifest=str(manifest_path.relative_to(repo)),manifest_sha256=file_hash(manifest_path),
        tasks=tasks,qdrant_url=qdrant_url,code=_code(),selection_kind='user_requested',critique=False,held_out_selected=all(c[3]=='selected' for c in choices))
    write_json(root/'plan.json',plan)
    return root


async def run_queue(repo,queue_id,execution,*,wait_for_process=None,parallel=False):
    repo=Path(repo).resolve();_identifier(queue_id);root=repo/'results/optimizer-pilot-queues'/queue_id
    plan=read_json(root/'plan.json')
    if plan['code']!=_code() or plan['manifest_sha256']!=file_hash(repo/plan['manifest']):
        raise PipelineError('Frozen queue source or manifest changed.')
    for parent in plan.get('parents',[]):
        for name,digest in parent['pins'].items():
            if file_hash(repo/name)!=digest:raise PipelineError('A retry ancestor changed.')
    for task in plan['tasks']:
        validate_export(repo,task['export'],frozen_pilot=task.get('export_source'))
        if task['export']['policy']['review'] and not (plan.get('held_out_selected') or plan.get('coaching_ranked') is True):
            raise PipelineError('Only a selected queue may use the original review workflow.')
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pid=os.getpid();ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        process=dict(pid=pid,process_start_ticks=ticks,started_at=datetime.now(timezone.utc).isoformat())
        write_json(root/'process.json',process)
        states={str(t['paper']):dict(status='queued',pilot_id=t['pilot_id'],workflow=t['workflow']) for t in plan['tasks']}
        def publish(task,stage,status='running',**values):
            now=datetime.now(timezone.utc).isoformat();states[str(task['paper'])].update(status=status,stage=stage,updated_at=now,**values)
            write_json(root/'status.json',dict(status='running',tasks=states,updated_at=now))
            child=repo/'results/optimizer-pilots'/task['pilot_id']
            write_json(child/'worker-status.json',dict(status=status,stage=stage,updated_at=now,
                selection_kind='user_requested',paper=task['paper'],workflow=task['workflow'],**values))
        for task in plan['tasks']:
            child=repo/'results/optimizer-pilots'/task['pilot_id'];child.mkdir(parents=True,exist_ok=True)
            write_json(child/'process.json',process)
            if not (child/'completion.json').exists():publish(task,'queued','queued')
        try:
            manifest=read_json(repo/plan['manifest'])
            if any(read_json(repo/t['entry']['config'])['author']!=manifest['judge'] for t in plan['tasks']):
                raise PipelineError('Exam-only admission requires the original author and judge deployment.')
            access=await verify_deployments(repo,root/'admission',manifest,execution,pilot_only=True)
            async def dispatch(task):
                child=repo/'results/optimizer-pilots'/task['pilot_id']
                if (child/'completion.json').exists():
                    verify_pilot_completion(repo,child)
                    publish(task,'finished',read_json(child/'summary.json')['status'],counts=read_json(child/'summary.json')['counts']);return
                write_json(repo/'results/optimizers'/plan['parent']/'active-user-pilot.json',dict(pilot_id=task['pilot_id']))
                try:
                    publish(task,'paper_resources')
                    condition=task['export']['policy']['condition']
                    if task.get('retry_of') or (child/'config.json').exists():
                        from .optimizer_course_resources import verify_resources
                        original=repo/'results/optimizer-pilots'/task['retry_of'] if task.get('retry_of') else child
                        saved=read_json(original/'config.json')['signature']
                        resources=dict(modules_file=saved['modules_file'],module_resources=saved['module_resources'],descriptor=saved['resource_descriptor'])
                        verify_resources(repo,task['entry'],read_json(repo/task['entry']['config']),
                            resources['modules_file'],resources['module_resources'],resources['descriptor'],rag=condition['rag'])
                    else:
                        while True:
                            try:
                                resources=await prepare_resources(repo,repo/task['resource_directory'] if task.get('resource_directory') else child/'paper-resources',task['entry'],execution,
                                    read_json(repo/task['entry']['config']),web=condition['web'],rag=condition['rag'],qdrant_url=plan['qdrant_url'])
                                break
                            except PipelineError as error:
                                if not task.get('resource_directory') or str(error)!='Shared paper resources are already being prepared.':
                                    raise
                                await asyncio.sleep(1)
                    publish(task,'solve_and_grade')
                    _,summary=await run_pilot(repo,task['pilot_id'],task['export'],execution,
                        resume=(child/'config.json').exists(),paper_number=task['paper'],paper_entry=task['entry'],
                        modules_file=resources['modules_file'],module_resources=resources['module_resources'],resource_descriptor=resources['descriptor'],
                        answer_allowances=manifest['answer_allowances'],answer_budget_mode='adaptive',
                        **({'empirical_data':task['empirical_data']} if task.get('empirical_data') else {}),
                        **({'export_source':task['export_source']} if task.get('export_source') else {}),
                        deployment_unavailable=list(dict.fromkeys([*plan.get('deployment_unavailable',[]),*access.get('deployment_unavailable',[])])),
                        **({'trial':manifest['trial']} if manifest.get('trial') else {}))
                    publish(task,'finished',summary['status'],counts=summary['counts'])
                except Exception as error:
                    (child/'queue-error.log').write_text(traceback.format_exc())
                    publish(task,'failed','failed',error_category=type(error).__name__)
            if parallel:
                await asyncio.gather(*(dispatch(t) for t in plan['tasks']))
            else:
                for task in plan['tasks']:await dispatch(task)
            failed=sum(t['status']=='failed' for t in states.values())
            write_json(root/'status.json',dict(status='partial' if failed else 'complete',tasks=states,failed_papers=failed,
                updated_at=datetime.now(timezone.utc).isoformat()))
        except BaseException as error:
            (root/'worker-error.log').write_text(traceback.format_exc())
            write_json(root/'status.json',dict(status='failed',tasks=states,error_category=type(error).__name__,
                updated_at=datetime.now(timezone.utc).isoformat()))
            raise
        finally:
            # The predecessor must pass this queue while its lease is still held.
            if wait_for_process:
                from ai_scientist.processes import process_alive
                while process_alive(wait_for_process):await asyncio.sleep(1)


async def run_queues(repo,queue_ids,execution,*,wait_for_process=None,parallel=False):
    """Independent queues share one request scheduler and retain their own leases."""
    if len(queue_ids)!=len(set(queue_ids)):
        raise PipelineError('Parallel queues must be distinct.')
    return await asyncio.gather(*(run_queue(repo,q,execution,wait_for_process=wait_for_process,parallel=parallel)
                                  for q in queue_ids),return_exceptions=True)


def prepare_failed_retry_queue(repo, queue_ids, queue_id):
    """One explicitly authorized additional pass over terminal zero-answer failures."""
    repo=Path(repo).resolve();_identifier(queue_id)
    root=repo/'results/optimizer-pilot-queues'/queue_id
    require_private(repo,[root]);tasks=[];parents=[];common=None
    for old_id in queue_ids:
        _identifier(old_id);old=repo/'results/optimizer-pilot-queues'/old_id
        plan=read_json(old/'plan.json');process=read_json(old/'process.json')
        proc=Path('/proc')/str(process['pid'])/'stat'
        if proc.exists() and int(proc.read_text().rsplit(')',1)[1].split()[19])==process['process_start_ticks']:
            raise PipelineError('The failed queue worker must have exited before an additional pass.')
        if read_json(old/'status.json')['status'] not in {'complete','partial','failed'}:
            raise PipelineError('The source queue must be terminal.')
        identity={k:plan[k] for k in ['parent','manifest','manifest_sha256','qdrant_url']}
        if common is not None and common!=identity:raise PipelineError('Retry queues must share their frozen manifest.')
        common=identity
        pins={str((old/name).relative_to(repo)):file_hash(old/name) for name in ['plan.json','status.json','process.json']}
        for task in plan['tasks']:
            parent=repo/'results/optimizer-pilots'/task['pilot_id']
            verify_pilot_completion(repo,parent)
            summary=read_json(parent/'summary.json')
            statuses=read_json(repo/'results/pipelines'/task['pilot_id']/'status.json')['papers']
            if (summary['counts'].get('validated',0) or not statuses or
                    any(s['status']!='failed' or s['error_category']!='BudgetError' for s in statuses)):
                raise PipelineError('This additional pass is restricted to zero-answer budget-aborted pilots.')
            for name in ['config.json','completion.json','summary.json']:
                pins[str((parent/name).relative_to(repo))]=file_hash(parent/name)
            tasks.append({**task,'pilot_id':f"paper{task['paper']}-{queue_id}",'retry_of':task['pilot_id']})
        parents.append(dict(queue=old_id,pins=pins))
    if not tasks or len({t['paper'] for t in tasks})!=len(tasks):raise PipelineError('Retry papers must be distinct.')
    root.mkdir(parents=True,exist_ok=False)
    write_json(root/'plan.json',dict(**common,tasks=tasks,code=_code(),critique=False,
        held_out_selected=True,selection_kind='authorized_additional_retry',parents=parents,
        spent_parent_requests_preserved=True))
    return root


def main():
    import argparse
    from ai_scientist.cli import _api_keys
    from ai_scientist.runner import RunOptions
    from ai_scientist.streaming_transport import SSEChatTransport
    from .optimizer_command import StudyExecution
    from .run import TRACING
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--run-id',required=True)
    parser.add_argument('--retry-of',action='append',required=True)
    args=parser.parse_args();repo=args.repo.resolve();_identifier(args.run_id)
    if any(os.environ.get(k,'').lower() in {'1','true','yes'} for k in TRACING):raise PipelineError('Disable external tracing.')
    root=prepare_failed_retry_queue(repo,args.retry_of,args.run_id)
    async def start():
        keys=_api_keys(repo,3)
        async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=RunOptions(concurrency=29,requests_per_minute=15,
                max_attempts=1,request_timeout=600,remote_tokenizer=True,provider_budget_fallback=True),
                credential_rates=[15,15,15],rate_limit_dir=repo/'data/rag/rate_limits',transport=SSEChatTransport()) as execution:
            await run_queue(repo,args.run_id,execution)
    asyncio.run(start())


if __name__=='__main__':main()
