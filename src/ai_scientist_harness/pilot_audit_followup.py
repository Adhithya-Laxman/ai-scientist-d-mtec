"""One final audit snapshot for grades still pending in the regular pilot queue."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

from ai_scientist import PipelineError
from ai_scientist.scoring import _identifier
from ai_scientist.storage import read_json, write_json, require_private
from .pilot_grading_audit import prepare
from ai_scientist.processes import process_alive as _alive


def ready(audit_status, queue_status, queue_alive):
    if audit_status in {'failed','interrupted'}:raise PipelineError('Initial audit stopped; inspect it before follow-up.')
    return audit_status=='complete' and queue_status not in {'running','queued'} and not queue_alive


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--previous',required=True);parser.add_argument('--audit-id',required=True);parser.add_argument('--queue-id',required=True);args=parser.parse_args()
    for name in [args.previous,args.audit_id,args.queue_id]:_identifier(name)
    repo=args.repo.resolve();previous=repo/'results/optimizer-pilot-audits'/args.previous
    queue=repo/'results/optimizer-pilot-queues'/args.queue_id
    root=repo/'results/optimizer-pilot-audit-followups'/args.audit_id
    require_private(repo,[root]);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),started_at=datetime.now(timezone.utc).isoformat()))
    def status(stage,**values):write_json(root/'status.json',dict(status=stage,updated_at=datetime.now(timezone.utc).isoformat(),**values))
    try:
        while True:
            a=read_json(previous/'status.json');q=read_json(queue/'status.json')
            if ready(a['status'],q['status'],_alive(read_json(queue/'process.json'))):break
            status('waiting',initial_audit=a['status'],queue=q['status']);time.sleep(30)
        ids={t['pilot_id'] for t in read_json(queue/'plan.json')['tasks']}
        ids.update(p['pilot']for p in read_json(previous/'plan.json')['papers'])
        child=prepare(repo,args.audit_id,previous=previous,pilot_ids=ids)
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(child/'runtime/src'))
        with (child/'worker.log').open('ab') as log:
            proc=subprocess.Popen([str(repo/'.venv/bin/python'),'-u','-m','ai_scientist_harness.pilot_grading_audit','--repo',str(repo),'--audit-id',args.audit_id],cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        status('running',child_audit=args.audit_id,child_pid=proc.pid)
        while not (child/'status.json').exists() and proc.poll() is None:time.sleep(1)
        if (child/'status.json').exists():
            with (child/'report-worker.log').open('ab') as log:
                subprocess.Popen([str(repo/'.venv/bin/python'),'-u','-m','ai_scientist_harness.pilot_audit_report','--repo',str(repo),'--audit-id',args.audit_id,'--watch'],cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while proc.poll() is None:time.sleep(30)
        status('complete' if proc.returncode==0 else 'failed',child_audit=args.audit_id,exit_code=proc.returncode)
    except BaseException as error:
        status('failed',error_category=type(error).__name__);raise


if __name__=='__main__':main()
