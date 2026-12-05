"""Resume a stopped coverage owner with new scheduling capacity, unchanged IDs.

Run this separately frozen controller with PYTHONPATH pointing at the parent's
verified frozen runtime. Scientific code and native execution identities stay
byte-identical; the new controller records the actual network admission capacity.
"""
import asyncio
import fcntl
import os
from pathlib import Path

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.runner import RunOptions
from ai_scientist.storage import file_hash, read_json, require_private, write_json
from ai_scientist.streaming_transport import SSEChatTransport
from ai_scientist_harness.baseline_queue import alive, now
from ai_scientist_harness.coverage_completion import run_queue
from ai_scientist_harness.optimizer_command import StudyExecution
from ai_scientist_harness.run import _code, TRACING


async def resume(repo, root):
    repo=Path(repo).resolve();root=Path(root).absolute()
    require_private(repo,[root]);config=read_json(root/'config.json')
    parent=repo/config['parent'];require_private(repo,[parent])
    if (not parent.is_relative_to(repo/'results/optimizer-pilot-followups')
            or any((parent/n).exists() for n in ('EXCLUDED.json','human-stop.json'))
            or type(config['concurrency']) is not int or not 1<=config['concurrency']<=128):
        raise PipelineError('Capacity continuation is outside its authorized scope.')
    if alive(config['process']):raise PipelineError('The exact previous coverage owner is still live.')
    for name,digest in config['pins'].items():
        path=repo/name;require_private(repo,[path])
        if file_hash(path)!=digest:raise PipelineError('A capacity handoff input changed.')
    plan=read_json(parent/'plan.json')
    if plan['code']!=_code() or read_json(parent/'process.json')!=config['process']:
        raise PipelineError('Use the unchanged frozen runtime and exact stopped owner.')
    keys=_api_keys(repo,5)
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'process.json').exists():raise PipelineError('Capacity launch already consumed; inspect its receipt.')
        write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(
            Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),started_at=now()))
        write_json(root/'status.json',dict(status='running',parent=config['parent'],
            concurrency=config['concurrency'],starts_per_minute=75,started_at=now()))
        async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=RunOptions(**plan['execution']),
                credential_rates=[15]*5,rate_limit_dir=repo/'data/rag/rate_limits',
                transport=SSEChatTransport()) as execution:
            # Preserve native option hashes; only this new process's admission gate changes.
            execution.semaphore=asyncio.Semaphore(config['concurrency'])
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
