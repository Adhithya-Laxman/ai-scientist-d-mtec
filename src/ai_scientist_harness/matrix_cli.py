#!/usr/bin/env python3
"""Solve and grade independent calculator/web/RAG combinations against frozen baselines."""

import argparse
import asyncio
from collections import Counter
import os
from pathlib import Path
import sys

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import read_json, require_private
from ai_scientist_harness.matrix import execute_matrix, select_combinations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--from-runs', '--from-run', nargs='+', required=True)
    parser.add_argument('--combinations', nargs='+', default=['all'], help='all, or e.g. calc+web+rag rag none')
    parser.add_argument('--papers', nargs='+', type=int, help='paper numbers within each parent; default every paper')
    parser.add_argument('--models', nargs='+', default=['all'], help='default: each parent\'s frozen cohort')
    parser.add_argument('--harness-c3', action='store_true', help='use separately recorded C3 literal question targeting')
    parser.add_argument('--api-key-count', type=int, default=1, help='independent numbered user keys, 15 starts/minute each')
    parser.add_argument('--concurrency', type=int, default=30)
    parser.add_argument('--requests-per-minute-per-user', type=float, default=15)
    parser.add_argument('--request-timeout', type=float, default=600)
    parser.add_argument('--qdrant-url', default=os.environ.get('QDRANT_URL', 'http://qdrant:6333'))
    parser.add_argument('--toolkit', type=Path, default=Path('../command_line_scoring'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--recover-from', help='Previous matrix: reuse verified successful checkpoints in a fresh recovery run')
    parser.add_argument('--no-live-monitor',action='store_true',help='Use an external host observer instead of the automatic process observer')
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        _identifier(args.run_id)
        for parent in args.from_runs:
            _identifier(parent)
        combinations = select_combinations(args.combinations)
        keys = _api_keys(repo, args.api_key_count)
        config = repo / 'results/pipelines' / args.from_runs[0] / 'config.json'
        require_private(repo, [config])
        options = dict(read_json(config)['execution'])
        options.update(concurrency=args.concurrency, requests_per_minute=args.requests_per_minute_per_user,
                       request_timeout=args.request_timeout)
        toolkit = args.toolkit if args.toolkit.is_absolute() else repo / args.toolkit
        limits = repo / 'data/rag/rate_limits'
        require_private(repo, [limits])
        async def run():
            async with Execution(keys[0], api_keys=keys[1:], options=RunOptions(**options), rate_limit_dir=limits) as execution:
                return await execute_matrix(repo, args.run_id, args.from_runs, execution=execution, toolkit=toolkit,
                    combinations=combinations, papers=args.papers, models=args.models,
                    resume=args.resume, qdrant_url=args.qdrant_url, recover_from=args.recover_from, monitor=not args.no_live_monitor,
                    harness_c3=args.harness_c3)
        directory, states = asyncio.run(run())
        counts = Counter(state['status'] for state in states)
        print(f"Matrix finished | complete={counts['complete']} partial={counts['partial']} failed={counts['failed']}")
        print(f'Report: {directory / "report.html"}')
        print(f'Live dashboard: {directory / "live.html"}')
        return 0 if counts['complete'] == len(states) else 2
    except KeyboardInterrupt:
        print('Stopped; repeat with --resume. Completed case checkpoints were preserved.', file=sys.stderr)
        return 130
    except Exception as error:
        message = str(error) if isinstance(error, PipelineError) else type(error).__name__
        print(f'Operation blocked: {message}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
