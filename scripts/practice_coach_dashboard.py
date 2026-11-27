"""Serve numeric coaching checkpoints independently of expensive launch admission."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--recovery-root', type=Path)
    parser.add_argument('--port', type=int, default=8768)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    runtime = args.runtime.resolve()
    runtime.relative_to(repo)
    sys.path.insert(0, str(runtime / 'src'))
    from ai_scientist_harness.optimizer import _read
    from ai_scientist_harness.optimizer_course_launch import _pinned
    from ai_scientist_harness.optimizer_dashboard import make_server
    from ai_scientist_harness.optimizer_dashboard import _alive, _load
    ui = load(repo / 'src/ai_scientist_harness/optimizer_course_dashboard.py',
        'ai_scientist_harness.current_coaching_ui')
    study = repo / 'results/optimizers' / args.run_id

    def snapshot():
        pointer = _read(repo, study / 'active-launch-proof.json')
        active = _read(repo, _pinned(repo, pointer['active_launch_proof']))
        result = ui.snapshot(repo,args.run_id,launch_resolver=lambda _repo,_run:active)
        result['launch_integrity']='metadata_checked'
        result['provenance_note']='Launch admission verifies the full frozen chain; this UI checks active metadata and published outcome identities.'
        if args.recovery_root:
            folder=args.recovery_root.resolve();folder.relative_to(repo)
            preparation=_load(repo,folder/'preparation-status.json',{})
            process=_load(repo,folder/'preparation-process.json',{})
            result['recovery']={'preparation_alive':_alive(process),
                'status':preparation.get('status') if preparation.get('status') in {'running','failed','complete'} else 'unknown'}
        return result

    if args.once:
        print(json.dumps(snapshot(), allow_nan=False))
        return
    with make_server(repo, args.port, status_reader=snapshot,
            html=repo / 'scripts/optimizer_quality_dashboard.html') as server:
        print(f'Practice Coach: http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
