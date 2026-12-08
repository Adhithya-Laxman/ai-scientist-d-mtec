"""Resume a stopped coverage owner with new scheduling capacity, unchanged IDs.

Run this separately frozen controller with PYTHONPATH pointing at the parent's
verified frozen runtime. Scientific code and native execution identities stay
byte-identical; the new controller records the actual network admission capacity.
"""
import asyncio
import fcntl
import os
from pathlib import Path
import json
import signal
import time

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.runner import RunOptions
from ai_scientist.storage import file_hash, read_json, require_private, write_json
from ai_scientist.streaming_transport import SSEChatTransport
from ai_scientist_harness.baseline_queue import alive, now
from ai_scientist_harness.coverage_completion import run_queue
from ai_scientist_harness.optimizer_command import StudyExecution
from ai_scientist_harness.run import _code, TRACING


def pending_completions(proof):
    """Count durable starts owned by this exact process, excluding saved results."""
    if not alive(proof):return 0
    roots=set()
    for fd in Path('/proc',str(proof['pid']),'fd').glob('*'):
        try:path=fd.readlink()
        except FileNotFoundError:continue
        if path.name=='.lock' and path.parent.name.startswith('pipe-'):roots.add(path.parent)
    pending=0
    for root in roots:
        journal=root/'journal.jsonl'
        if not journal.exists():continue
        for line in journal.read_text().splitlines():
            try:event=json.loads(line)
            except ValueError:return 1  # Wait for a journal append to settle.
            if event.get('event')=='request_started' and not (root/'jobs'/(event['job_id']+'.json')).exists():pending+=1
    return pending


async def drain_group(repo,root,config,keys):
    from ai_scientist.runner import _StartLimiter
    from ai_scientist.storage import fingerprint
    limiters=[_StartLimiter(15,asyncio.sleep,time.time,repo/'data/rag/rate_limits'/(fingerprint(key)+'.quota')) for key in keys]
    processes=config['drain_processes'];quiet=None
    while True:
        for limiter in limiters:limiter.pause(30)
        counts=[pending_completions(p) for p in processes]
        quiet=(quiet if quiet is not None else time.monotonic()) if not any(counts) else None
        write_json(root/'status.json',dict(status='draining_existing_completions',in_flight=sum(counts),
            owners=len(processes),updated_at=now(),grading_denominator=None))
        if quiet is not None and time.monotonic()-quiet>=30:break
        await asyncio.sleep(5)
    # New admission is paused; completed caches and all unknown preflights remain untouched.
    for process in processes:
        if pending_completions(process):raise PipelineError('An admitted completion appeared during handoff.')
        if alive(process):os.kill(process['pid'],signal.SIGTERM)
    while any(alive(p) for p in processes):await asyncio.sleep(1)
    write_json(root/'drain-completion.json',dict(completed_at=now(),interrupted_completion_requests=0,
        unknown_preflights='preserved; never reset or replayed'))


def install_revisions(repo,config,execution):
    import importlib.util
    from types import MethodType
    from ai_scientist_harness import benchmark_refresh,coverage_completion
    def load(name,relative):
        path=repo/relative;require_private(repo,[path])
        if file_hash(path)!=config['pins'][relative]:raise PipelineError('Technical revision changed.')
        spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module);return module
    if config.get('admission_source'):
        gate=load('technical_admission',config['admission_source'])
        for _,limiter in execution._credentials:limiter.wait=MethodType(gate.wait_for_start,limiter)
    if config.get('grading_source'):
        grading=load('ai_scientist_harness._technical_grading_revision',config['grading_source'])
        benchmark_refresh.judge_answer=grading.judge_answer
    if config.get('retry_source'):
        retry=load('ai_scientist_harness._sealed_retry_revision',config['retry_source'])
        coverage_completion.retry_pilot=retry.retry_pilot
    if config.get('completion_source'):
        import ast
        path=repo/config['completion_source'];require_private(repo,[path])
        if file_hash(path)!=config['pins'][config['completion_source']]:raise PipelineError('Cache revision changed.')
        names={'completed_baseline','harness_task'}
        nodes=[n for n in ast.parse(path.read_text()).body
               if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
        if {n.name for n in nodes}!=names:raise PipelineError('Cache revision functions are missing.')
        namespace=dict(vars(coverage_completion))
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
        coverage_completion.harness_task=namespace['harness_task']
        original_baseline=coverage_completion.baseline_task
        async def baseline(repo,root,task,plan,execution):
            cached=namespace['completed_baseline'](repo,root,task)
            return cached if cached is not None else await original_baseline(repo,root,task,plan,execution)
        coverage_completion.baseline_task=baseline
    aliases=config.get('ownership_aliases',[]);original=coverage_completion.alive
    def owner_alive(proof):
        if original(proof):return True
        for alias in aliases:
            if proof!=alias['process']:continue
            controller=repo/alias['controller']
            if (controller/'process.json').exists():return original(read_json(controller/'process.json'))
            return (controller/'launch-attempt.json').exists() and not (controller/'failure.json').exists()
        return False
    coverage_completion.alive=owner_alive


def launch_companions(repo,config):
    import subprocess
    for relative in config.get('companions',[]):
        root=repo/relative;require_private(repo,[root]);child=read_json(root/'config.json')
        attempt=root/'launch-attempt.json'
        if attempt.exists():raise PipelineError('Companion launch is already consumed.')
        write_json(attempt,dict(attempted_at=now(),never_replay=True))
        env={**os.environ,'PYTHONPATH':str(repo/child['parent']/'runtime/src'),'PYTHONDONTWRITEBYTECODE':'1'}
        with (root/'worker.log').open('ab') as log:
            process=subprocess.Popen([str(repo/'.venv/bin/python'),str(root/'controller.py'),'--repo',str(repo),'--root',str(root)],
                env=env,cwd=repo,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        write_json(root/'launcher-process.json',dict(pid=process.pid,process_start_ticks=int(
            Path('/proc',str(process.pid),'stat').read_text().rsplit(')',1)[1].split()[19]),started_at=now()))


async def resume(repo, root):
    repo=Path(repo).resolve();root=Path(root).absolute()
    require_private(repo,[root]);config=read_json(root/'config.json')
    parent=repo/config['parent'];require_private(repo,[parent])
    if (not parent.is_relative_to(repo/'results/optimizer-pilot-followups')
            or any((parent/n).exists() for n in ('EXCLUDED.json','human-stop.json'))
            or type(config['concurrency']) is not int or not 1<=config['concurrency']<=128):
        raise PipelineError('Capacity continuation is outside its authorized scope.')
    for name,digest in config['pins'].items():
        path=repo/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('A capacity handoff input changed.')
    plan=read_json(parent/'plan.json')
    if plan['code']!=_code() or read_json(parent/'process.json')!=config['process']:
        raise PipelineError('Use the unchanged frozen runtime and exact stopped owner.')
    if alive(config['process']) and not config.get('drain_processes'):
        raise PipelineError('The exact previous coverage owner is still live.')
    keys=_api_keys(repo,5)
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'process.json').exists():raise PipelineError('Capacity launch already consumed; inspect its receipt.')
        if config.get('drain_processes'):await drain_group(repo,root,config,keys)
        if alive(config['process']):raise PipelineError('Previous owner has not exited.')
        write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(
            Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),started_at=now()))
        write_json(root/'status.json',dict(status='running',parent=config['parent'],
            concurrency=config['concurrency'],starts_per_minute=75,started_at=now()))
        async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=RunOptions(**plan['execution']),
                credential_rates=[15]*5,rate_limit_dir=repo/'data/rag/rate_limits',
                transport=SSEChatTransport()) as execution:
            # Preserve native option hashes; only this new process's admission gate changes.
            execution.semaphore=asyncio.Semaphore(config['concurrency'])
            if any(config.get(k) for k in ('admission_source','grading_source','retry_source','completion_source','ownership_aliases')):
                install_revisions(repo,config,execution)
            launch_companions(repo,config)
            await run_queue(repo,parent,execution)
        state=read_json(parent/'status.json')
        write_json(root/'status.json',dict(status=state['status'],done=state['done'],total=state['total'],
            parent=config['parent'],concurrency=config['concurrency'],completed_at=now()))
        write_json(root/'completion.json',dict(completed_at=now(),pins={
            str(p.relative_to(repo)):file_hash(p) for p in
            (root/'config.json',root/'status.json',parent/'completion.json')}))


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    if any(os.environ.get(k,'').lower() in {'true','1'} for k in TRACING):raise PipelineError('Disable external tracing.')
    root=args.root.absolute();repo=args.repo.resolve();require_private(repo,[root])
    manifest=read_json(root/'runtime-source.json')
    if file_hash(Path(__file__))!=manifest['controller_sha256']:
        raise PipelineError('Frozen capacity controller changed.')
    for name,digest in manifest['files'].items():
        path=repo/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('Frozen capacity source changed.')
    try:asyncio.run(resume(repo,root))
    except BaseException as error:
        write_json(root/'failure.json',dict(error_category=type(error).__name__,at=now()))
        raise


if __name__=='__main__':main()
