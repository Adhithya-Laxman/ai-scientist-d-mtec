"""Read-only dashboard entry point for the separately sealed quality episode."""
import argparse
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import sys

from ai_scientist import PipelineError
from ai_scientist_harness.optimizer import _read
from ai_scientist_harness.optimizer_course_launch import _pinned
from ai_scientist_harness.optimizer_course_accounting import safe_summary
from ai_scientist_harness.optimizer_course_dashboard import snapshot as base_snapshot
from ai_scientist_harness.optimizer_course_quality_dashboard import quality_progress
from ai_scientist_harness.optimizer_dashboard import _alive, make_server


def _load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def quality_snapshot(repo,run_id,descriptor):
    repo=Path(repo).resolve()
    try:
        proof=_read(repo,_pinned(repo,descriptor))
        composition=_read(repo,_pinned(repo,proof['composition']))
        coordinator=_load(_pinned(repo,composition['extensions']['coordinator.py']),'quality_dashboard_coordinator')
        active=coordinator.active_quality_launch(repo,run_id)
        # active_quality_launch has already verified this exact proof and every episode.
        if active.get('quality_proof')!=descriptor or proof['run_id']!=run_id:
            raise PipelineError('Dashboard requires the exact active quality execution.')
        repair=_load(_pinned(repo,composition['extensions']['quality_repair.py']),'quality_dashboard_repair')
        result=quality_progress(repo,run_id,base_snapshot(repo,run_id,launch_resolver=lambda _repo,_run:active),
            plan_descriptor=composition['repair_plan'],repair_module=repair)
        plan=repair.verify_plan(repo,composition['repair_plan'])
        result['repair_accounting']=safe_summary(repo,repair._path(repo,plan['directory']))
        result['launch_integrity']='verified';result['process_alive']=_alive(active)
        return result
    except Exception:
        # No earlier worker identity or unverified partial progress may escape this boundary.
        return {'now':datetime.now(timezone.utc).isoformat(),'run_id':run_id,
            'status':'failed','stage':'unknown','launch_integrity':'failed','integrity':'failed',
            'process_alive':False,'error_category':'PipelineError','practice':[],
            'grades':{},'comparisons':[],'repair_accounting':{'status':'unavailable'}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--quality-proof',type=Path,required=True)
    parser.add_argument('--quality-sha256',required=True)
    parser.add_argument('--port',type=int,default=8768)
    parser.add_argument('--html',type=Path,required=True)
    args=parser.parse_args(argv);repo=args.repo.resolve()
    path=args.quality_proof.absolute()
    descriptor={'path':str(path.relative_to(repo)),'sha256':args.quality_sha256}
    with make_server(repo,args.port,status_reader=lambda:quality_snapshot(repo,args.run_id,descriptor),html=args.html) as server:
        server.serve_forever()


if __name__=='__main__':main()
