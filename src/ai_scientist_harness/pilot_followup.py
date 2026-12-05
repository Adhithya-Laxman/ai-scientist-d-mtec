"""Wait for completed course selection, then run its best regular exam policy."""
import asyncio
import fcntl
import os
from datetime import datetime,timezone
from pathlib import Path
import traceback

from ai_scientist import PipelineError
from ai_scientist.storage import read_json,write_json,fingerprint
from .optimizer import _read
from .pilot_queue import prepare_queue,run_queue


async def follow_selected(repo,parent_id,followup_id,execution,*,preceding_queue,targets=None,sleep=asyncio.sleep):
    from ai_scientist.scoring import _identifier
    for name in (parent_id,followup_id,preceding_queue):_identifier(name)
    repo=Path(repo).resolve();root=repo/'results/optimizer-pilot-followups'/followup_id
    root.mkdir(parents=True,exist_ok=True)
    manifest=read_json(repo/'results/optimizers'/parent_id/'runtime/manifest.json')
    targets=targets or {2:[3,4],4:[19,20]}
    config=dict(parent=parent_id,preceding_queue=preceding_queue,targets={str(k):v for k,v in targets.items()},critique=False)
    if (root/'config.json').exists() and read_json(root/'config.json')!=config:
        raise PipelineError('Automatic pilot scope changed.')
    write_json(root/'config.json',config)
    with (root/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=ticks))
        states={str(k):dict(status='waiting_for_selection',papers=v) for k,v in targets.items()}
        def publish(status='waiting'):
            write_json(root/'status.json',dict(status=status,courses=states,updated_at=datetime.now(timezone.utc).isoformat()))
        publish()
        try:
            while any(s['status'] not in {'complete','partial','failed'} for s in states.values()):
                prior=read_json(repo/'results/optimizer-pilot-queues'/preceding_queue/'status.json')
                if prior['status'] in {'running','queued'}:
                    publish();await sleep(30);continue
                for ordinal,papers in targets.items():
                    state=states[str(ordinal)]
                    if state['status'] in {'complete','partial','failed'}:continue
                    course=manifest['courses'][ordinal-1]
                    child=parent_id+'-course-'+fingerprint(course['id'])[:12]
                    archive=_read(repo,repo/'results/optimizers'/child/'archive.json')
                    if archive['status']!='complete':continue
                    queue_id=followup_id+'-course-'+str(ordinal)
                    try:
                        queue_root=repo/'results/optimizer-pilot-queues'/queue_id
                        if not (queue_root/'plan.json').exists():
                            prepare_queue(repo,parent_id,queue_id,[(n,ordinal,0,'selected') for n in papers],qdrant_url='http://172.18.0.2:6333')
                        state.update(status='running',queue_id=queue_id);publish('running')
                        await run_queue(repo,queue_id,execution)
                        state['status']=read_json(queue_root/'status.json')['status']
                    except Exception as error:
                        (root/('course-'+str(ordinal)+'-error.log')).write_text(traceback.format_exc())
                        state.update(status='failed',error_category=type(error).__name__)
                    publish()
                if any(s['status'] not in {'complete','partial','failed'} for s in states.values()):await sleep(30)
            publish('complete' if all(s['status']=='complete' for s in states.values()) else 'partial')
        except BaseException as error:
            (root/'worker-error.log').write_text(traceback.format_exc());publish('failed');raise
