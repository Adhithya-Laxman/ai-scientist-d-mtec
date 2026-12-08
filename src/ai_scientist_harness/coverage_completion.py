"""Bounded, explicitly targeted exam coverage recovery after existing owners exit."""
import asyncio
import fcntl
import os
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.pipeline import Pipeline, _answers, _checkpoint, _strict_json
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from .baseline_queue import alive, answer_status, now, run_paper, available_baseline, saved_grade_candidates
from .optimizer_pilot import verify_pilot_completion
from .pilot_recovery import recovered_rows
from .pilot_retry import retry_pilot
from .run import _code

PAPERS=(1,4,5,6,7,11,12,13,15,16,17,18,19)
TECHNICAL_ERRORS={'transport_error','incomplete_answer','invalid_response','invalid_harness_answer',
    'invalid_batch_answer','PipelineError',*(f'http_{code}' for code in (408,425,429,500,502,503,504)),
    'tokenize_transport_error',*(f'tokenize_http_{code}' for code in (408,425,429,500,502,503,504))}


def technical_targets(rows,targets,reasons=None):
    cells={(r['model'],r['qid']):r for r in rows};reasons=reasons or {}
    return sorted(k for k in targets if cells.get(k,{}).get('status') in {'failed','grade_failed'} or
        cells.get(k,{}).get('status') in {'solver_failed','solver_unanswered'} and
        (cells[k].get('error_category') or reasons.get(k)) in TECHNICAL_ERRORS)


def previous_owner_alive(repo,previous):
    if alive(previous['process']):return True
    if not previous.get('controller'):return False
    controller=repo/previous['controller'];require_private(repo,[controller])
    if (controller/'process.json').exists():return alive(read_json(controller/'process.json'))
    if (controller/'launcher-process.json').exists():return alive(read_json(controller/'launcher-process.json'))
    if previous.get('handoff_process') and alive(previous['handoff_process']):return True
    return (controller/'launch-attempt.json').exists() and not (controller/'failure.json').exists()


def missing_units(rows, models, qids, condition):
    """Zero marks are complete; failure, absence and unanswered are not."""
    cells={(r['model'],r['qid']):r for r in rows if r.get('condition')==condition}
    if len(cells)!=sum(r.get('condition')==condition for r in rows):
        raise PipelineError('Duplicate coverage identity.')
    return sorted((m,q) for m in models for q in qids
        if cells.get((m,q),{}).get('status')!='quarantined' and
            (cells.get((m,q),{}).get('status')!='validated' or cells[m,q].get('policy_zero')))


def policy_id(config):
    signature=config['signature'];policy=signature['export']['policy']
    tools=signature.get('calculation_tools');empirical=signature.get('empirical_data')
    return fingerprint([policy,tools,empirical]) if tools else fingerprint([policy,empirical]) if empirical else fingerprint(policy)


def parent_for(repo, task):
    candidates=[]
    candidates_paths=([repo/p for p in task['candidate_parents']] if 'candidate_parents' in task else
                      (repo/'results/optimizer-pilots').glob('*'))
    for root in candidates_paths:
        if (root/'EXCLUDED.json').exists() or not (root/'completion.json').exists():continue
        config=read_json(root/'config.json')
        if config['signature'].get('paper_number')!=task['paper'] or policy_id(config)!=task['policy']:continue
        status=read_json(root/'worker-status.json')
        candidates.append((status['updated_at'],root))
    if not candidates:raise PipelineError('No verified terminal exact-policy parent.')
    root=max(candidates)[1];verify_pilot_completion(repo,root)
    return root


def check_plan(repo, plan):
    if (plan['code']!=_code() or plan['papers']!=list(PAPERS) or len(plan['models'])!=17
            or len(set(plan['models']))!=17 or plan['credential_count']!=5
            or plan['credential_rates']!=[15]*5 or plan['max_new_passes']!=1):
        raise PipelineError('Coverage recovery scope or frozen runtime changed.')
    identities=[(t['kind'],t['paper'],t.get('policy')) for t in plan['tasks']]
    if (len(set(identities))!=len(identities) or any(t['paper'] not in PAPERS for t in plan['tasks'])
            or any(t['kind'] not in {'baseline','harness'} for t in plan['tasks'])):
        raise PipelineError('Coverage tasks must be unique retained configurations.')
    for name,digest in plan['pins'].items():
        path=repo/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('A coverage input changed.')


def saved_baseline(repo, path, models, qids):
    """Read verified structured caches locally; never expose answer payloads."""
    if path is None:return set()
    checkpoint=available_baseline(repo,repo/path)
    pipeline=object.__new__(Pipeline);pipeline.repo=repo
    found=set()
    for record in pipeline.records(checkpoint):
        if record['model_key'] not in models or record['status']!='success':continue
        try:answers=_answers(_strict_json(record['answer_markdown']),set(qids))
        except (ValueError,KeyError,TypeError,PipelineError):continue
        found.update((record['model_key'],qid) for qid,a in answers.items() if answer_status(a)=='ready')
    return found


def completed_baseline(repo, root, task):
    directory=repo/'results/baseline-retries'/f'{root.name}-p{task["paper"]}'
    if not (directory/'completion.json').exists():return None
    proof=read_json(directory/'completion.json')
    required={str((directory/n).relative_to(repo)) for n in ('grades-private.json','status.json','scope.json')}
    if not required<=set(proof['pins']):raise PipelineError('Completed baseline proof is incomplete.')
    for name,digest in proof['pins'].items():
        path=repo/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('Completed baseline artifact changed.')
    scope=read_json(directory/'scope.json');status=read_json(directory/'status.json')
    if (scope['parent']!=task['parent_id'] or scope['paper']!=task['paper']
            or status['status']!='complete' or status['done']!=status['target']):
        raise PipelineError('Completed baseline scope changed.')
    return status


async def baseline_task(repo, root, task, plan, execution):
    cached=completed_baseline(repo,root,task)
    if cached is not None:return cached
    from .baseline_recovery import overlay_baseline
    pilot=repo/task['pilot'];await asyncio.to_thread(verify_pilot_completion,repo,pilot)
    config=read_json(pilot/'config.json');entry=config['signature']['paper_entry']
    excluded={r['qid'] for r in config['plan'].get('quarantined',[]) if r['paper']==task['paper']}
    qids=[q['id'] for q in read_json(pilot/'inputs/original-rubric/grading.json')['questions'] if q['id'] not in excluded]
    original=repo/task['original']
    if task['fresh']:
        proof=read_json(original/'completion.json');grades=original/'grades-private.json'
        digest=proof.get('artifacts',{}).get('grades-private.json') or proof.get('pins',{}).get(str(grades.relative_to(repo)))
        if file_hash(grades)!=digest:raise PipelineError('Original baseline grades changed.')
        rows,_=overlay_baseline(repo,task['parent_id'],read_json(grades),task['paper'],plan['models'],qids)
    else:
        rows=read_json(original)
        rows,_=overlay_baseline(repo,task['parent_id'],rows,task['paper'],plan['models'],qids)
    targets=set(missing_units([r for r in rows if r['paper']==task['paper']],plan['models'],qids,'none'))
    if plan.get('technical_only'):targets=set(technical_targets([r for r in rows if r['paper']==task['paper']],targets))
    if not targets:return dict(status='complete',target=0,success=0,failed=0,reused=True)
    all_ids=[q['id'] for q in read_json(pilot/'inputs/original-rubric/grading.json')['questions']]
    candidates=[]
    sources={repo/name for name in task.get('saved_grade_sources',[])}
    for prefix in task.get('saved_pipeline_prefixes',[]):
        sources.update((repo/'results/pipelines').glob(prefix+'-*'))
    sources=sorted((s for s in sources if (s/'completion.json').exists()),
                   key=lambda s:read_json(s/'completion.json').get('completed_at',''))
    for source in sources:
        if (source/'completion.json').exists():candidates.extend(saved_grade_candidates(repo,source,pilot))
    candidates={(c['model'],c['qid']):c for c in candidates if (c['model'],c['qid']) in targets}
    pending=targets-set(candidates);batches=[]
    paths=task.get('saved_baselines',[task.get('saved_baseline')])
    paths=[str(p.relative_to(repo)) for s in reversed(sources) for p in s.glob('papers/*/baseline.json')]+paths
    for i,path in enumerate(dict.fromkeys(paths)):
        if path and (repo/path).exists():
            saved=set(saved_baseline(repo,path,plan['models'],all_ids)) & pending
            batches.append((f'saved-{i}' if 'saved_baselines' in task or task.get('saved_pipeline_prefixes') else 'saved',saved,path));pending-=saved
    batches.extend([('grade',set(candidates),None),('solve',pending,None)]);output=[]
    async def batch(mode,units,path):
        if not units:return
        child=dict(paper=task['paper'],pilot=task['pilot'],run_id=root.name+f'-p{task["paper"]}-'+mode,
                   target_units=[list(k) for k in sorted(units)])
        if path:child['saved_baseline']=path
        if mode=='grade':child['saved_answers']=[candidates[k] for k in sorted(units)]
        options=dict(protocol='structured-baseline-v1-frozen-pilot-judge-v1',code=_code(),toolkit=plan['toolkit'],
                     models=[m for m in plan['models'] if any(k[0]==m for k in units)],
                     credential_slots=list(range(1,6)),credential_rates=[15]*5)
        await run_paper(repo,root,child,options,execution)
        folder=repo/'results/pipelines'/child['run_id']
        rows=read_json(folder/'grades-private.json')
        if {(r['model'],r['qid']) for r in rows}!=units:raise PipelineError('Targeted baseline coverage changed.')
        output.extend(dict(r,parent_run_id=task['parent_id']) for r in rows)
    settled=await asyncio.gather(*(batch(mode,units,path) for mode,units,path in batches),return_exceptions=True)
    for result in settled:
        if isinstance(result,BaseException):raise result
    result=repo/'results/baseline-retries'/f'{root.name}-p{task["paper"]}'
    write_json(result/'grades-private.json',output)
    summary=dict(status='complete',target=len(targets),done=len(output),success=sum(r['status']=='validated' for r in output),
                 failed=sum(r['status']!='validated' for r in output),remaining=0,completed_at=now())
    write_json(result/'status.json',summary)
    write_json(result/'scope.json',dict(parent=task['parent_id'],paper=task['paper'],targets=[list(k) for k in sorted(targets)]))
    files=[result/n for n in ('grades-private.json','status.json','scope.json')]
    write_json(result/'completion.json',dict(pins={str(p.relative_to(repo)):file_hash(p) for p in files},completed_at=now()))
    return summary


async def harness_task(repo, root, task, plan, execution):
    child=root.name+f'-p{task["paper"]}-h{task["rank"]}'
    existing=repo/'results/optimizer-pilot-retries'/child/'config.json'
    reuse=plan.get('reuse_saved_answers',False)
    if existing.exists():
        frozen=read_json(existing);parent=repo/'results/optimizer-pilots'/frozen['parent']
        require_private(repo,[parent]);await asyncio.to_thread(verify_pilot_completion,repo,parent)
        config=read_json(parent/'config.json')
        if (config['signature']['paper_number']!=task['paper'] or policy_id(config)!=task['policy']
                or 'candidate_parents' in task and str(parent.relative_to(repo)) not in task['candidate_parents']):
            raise PipelineError('Existing coverage retry has a different frozen parent.')
        targets=frozen['retry']+frozen['saved_prose'];reuse='recovery_parents' in frozen
    else:
        parent=await asyncio.to_thread(parent_for,repo,task);raw=read_json(parent/'grades-private.json')
        rows,recoveries,_=recovered_rows(repo,parent,raw)
        ids=[q['id'] for q in read_json(parent/'inputs/original-rubric/grading.json')['questions']]
        targets=missing_units(rows,plan['models'],ids,'optimized')
        if plan.get('technical_only'):
            reasons={}
            sources=[repo/'results/pipelines'/parent.name]+[repo/'results/optimizer-pilot-retries'/n for n in recoveries]
            for source in sources:
                for path in source.glob('papers/*/harness_trace.json'):
                    for model,items in read_json(path)['models'].items():
                        for item in items:reasons[model,item['question_id']]=item.get('error_category')
            targets=technical_targets(rows,targets,reasons)
    if not targets:return dict(status='complete',target=0,success=0,failed=0,reused=True)
    # The parent remains immutable; this explicit new pass gets distinct native IDs.
    _,summary=await retry_pilot(repo,parent.name,child,execution,units=[list(k) for k in targets],require_locators=True,
                              reuse_recoveries=reuse)
    status=read_json(repo/'results/optimizer-pilot-retries'/child/'status.json')
    return dict(status='complete',target=status['target'],success=status['success'],failed=status['failed'],run_id=child)


async def run_queue(repo, root, execution):
    repo=Path(repo).resolve();root=Path(root);plan=read_json(root/'plan.json');check_plan(repo,plan)
    if execution.credential_count!=5 or execution.credential_rates!=[15]*5:
        raise PipelineError('Use five distinct credentials sharing75 starts/minute.')
    states={t['id']:dict(status='queued',paper=t['paper'],kind=t['kind'],target=None) for t in plan['tasks']}
    def publish(status):
        values=list(states.values())
        write_json(root/'status.json',dict(status=status,tasks=states,done=sum(s['status'] in {'complete','failed'} for s in values),
            total=len(values),successful_tasks=sum(s['status']=='complete' and not s.get('failed') for s in values),
            failed_tasks=sum(s['status']=='failed' or bool(s.get('failed')) for s in values),updated_at=now()))
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),started_at=now()))
        while not plan.get('parallel_tasks') and any(alive(proof) for proof in plan['wait_processes']):
            publish('waiting_for_existing_workers');await asyncio.sleep(30)
        check_plan(repo,plan)
        async def task_run(task):
            state=states[task['id']]
            try:
                for previous in task.get('wait_tasks', []):
                    owner=repo/previous['root']
                    while True:
                        prior=read_json(owner/'status.json')['tasks'][previous['task']]
                        if prior['status']=='complete' or not previous_owner_alive(repo,previous):break
                        state['status']='waiting_for_previous_task';publish('running');await asyncio.sleep(30)
                while any(not (repo/p/'completion.json').exists() for p in task.get('wait_pilots',[])):
                    for p in task['wait_pilots']:
                        child=repo/p
                        if (child/'completion.json').exists():continue
                        status=read_json(child/'worker-status.json')
                        if status.get('status')=='failed' or not alive(read_json(child/'process.json')):
                            raise PipelineError('Same-configuration owner stopped without terminal proof.')
                    state['status']='waiting_for_same_configuration';publish('running');await asyncio.sleep(30)
                state['status']='running';publish('running')
                result=await {'baseline':baseline_task,'harness':harness_task}[task['kind']](repo,root,task,plan,execution)
                state.update(result)
            except Exception as error:
                state.update(status='failed',error_category=type(error).__name__)
                # Private error details stay on disk; no document payload is exported.
                write_json(root/'errors'/(task['id']+'.json'),dict(error_category=type(error).__name__,message=str(error),at=now()))
            publish('running')
        await asyncio.gather(*(task_run(t) for t in plan['tasks']))
        failed=any(s['status']=='failed' or s.get('failed') for s in states.values())
        publish('partial' if failed else 'complete')
        write_json(root/'completion.json',dict(status='partial' if failed else 'complete',completed_at=now(),
            artifacts={n:file_hash(root/n) for n in ('plan.json','status.json')}))


def main():
    import argparse
    from ai_scientist.cli import _api_keys
    from ai_scientist.runner import RunOptions
    from ai_scientist.streaming_transport import SSEChatTransport
    from .optimizer_command import StudyExecution
    from .run import TRACING
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    if any(os.environ.get(k,'').lower() in {'true','1'} for k in TRACING):raise PipelineError('Disable external tracing.')
    repo=args.repo.resolve();root=args.root.absolute();require_private(repo,[root])
    frozen=read_json(root/'runtime-source.json')
    if file_hash(root/'plan.json')!=frozen['plan_sha256']:raise PipelineError('Frozen queue plan changed.')
    for name,digest in frozen['files'].items():
        path=root/'runtime'/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('Frozen queue runtime changed.')
    keys=_api_keys(repo,5)
    options=RunOptions(**read_json(root/'plan.json')['execution'])
    async def run():
        async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=options,credential_rates=[15]*5,
                rate_limit_dir=repo/'data/rag/rate_limits',transport=SSEChatTransport()) as execution:
            await run_queue(repo,root,execution)
    try:asyncio.run(run())
    except BaseException as error:
        write_json(root/'failure.json',dict(status='failed',error_category=type(error).__name__,at=now()))
        raise


if __name__=='__main__':main()
