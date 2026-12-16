#!/usr/bin/env python3
"""Prepare all course/paper vectors on GPU, optionally benchmark one paper alongside it."""

import argparse
import asyncio
from pathlib import Path
import os
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.progress import logger, progress_log
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import read_json, require_private
from ai_scientist_harness.hybrid_rag import vector_client
from ai_scientist_harness.library import prepare_library
from ai_scientist_harness.local_vision import LocalVisualEncoder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--api-key-count', type=int, default=1)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4,
                        help='parallel document preparation jobs; one shared GPU encoder')
    parser.add_argument('--concurrency', type=int, default=30)
    parser.add_argument('--requests-per-minute-per-user', type=float, default=15)
    parser.add_argument('--request-timeout', type=float, default=600)
    parser.add_argument('--qdrant-url', default=os.environ.get('QDRANT_URL', 'http://qdrant:6333'))
    parser.add_argument('--benchmark-run', help='optional paper-1 RAG run to execute concurrently with preparation')
    parser.add_argument('--from-run', help='Prepare only the selected paper and course from this baseline')
    parser.add_argument('--paper', type=int, default=1)
    parser.add_argument('--models', nargs='+', default=['all'])
    parser.add_argument('--toolkit', type=Path, default=Path('../command_line_scoring'))
    parser.add_argument('--resume', action='store_true', help='resume an existing benchmark; preparation always reuses caches')
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        _identifier(args.run_id)
        if args.benchmark_run:
            _identifier(args.benchmark_run)
            if not args.from_run:
                raise PipelineError('--from-run is required with --benchmark-run.')
            _identifier(args.from_run)
        selected_papers = None
        if args.from_run and not args.benchmark_run:
            from ai_scientist_harness.run import parent_papers
            _identifier(args.from_run)
            parent = repo/'results/pipelines'/args.from_run/'config.json'
            require_private(repo, [parent])
            papers = parent_papers(repo, read_json(parent))
            if not 1 <= args.paper <= len(papers):
                raise PipelineError('Select an existing paper inside the baseline.')
            selected_papers = [papers[args.paper-1]]
        keys = _api_keys(repo, args.api_key_count)
        options = {}
        if args.benchmark_run:
            parent = repo / 'results/pipelines' / args.from_run / 'config.json'
            require_private(repo, [parent])
            options.update(read_json(parent)['execution'])
        options.update(concurrency=args.concurrency, requests_per_minute=args.requests_per_minute_per_user,
                       request_timeout=args.request_timeout)
        options.setdefault('remote_tokenizer', True)
        options.setdefault('provider_budget_fallback', True)
        options = RunOptions(**options)
        encoder = LocalVisualEncoder()
        directory = repo / 'data/rag/library_runs' / args.run_id
        log = directory / 'progress.log'
        limits = repo / 'data/rag/rate_limits'
        require_private(repo, [log, limits])
        directory.mkdir(parents=True, exist_ok=True)

        async def run():
            async with Execution(keys[0], api_keys=keys[1:], options=options, rate_limit_dir=limits) as execution, \
                    vector_client(args.qdrant_url) as vectors:
                jobs = [prepare_library(repo, args.run_id, execution, vectors, encoder, workers=args.workers, **({'selected_papers': selected_papers} if selected_papers is not None else {}))]
                if args.benchmark_run:
                    from scripts.run_course_rag import execute
                    toolkit = args.toolkit if args.toolkit.is_absolute() else repo / args.toolkit
                    jobs.append(execute(repo, args.benchmark_run, args.from_run, execution, toolkit,
                        paper=args.paper, models=args.models, resume=args.resume,
                        qdrant_url=args.qdrant_url, visual_encoder=encoder, vectors=vectors))
                return await asyncio.gather(*jobs, return_exceptions=True)
        with progress_log(log):
            logger.info('GPU library cycle started | run=%s users=%s starts_per_minute=%s workers=%s backend=cuda',
                        args.run_id, len(keys), len(keys) * options.requests_per_minute, args.workers)
            results = asyncio.run(run())
        failed = False
        for index, result in enumerate(results):
            label = 'Library' if index == 0 else 'Paper benchmark'
            if isinstance(result, BaseException):
                print(f'{label} stopped | error_category={type(result).__name__}', file=sys.stderr)
                failed = True
            elif index == 0:
                counts = result['counts']
                print(f"Library finished | courses={counts['courses_complete']} papers={counts['papers_complete']} failed={counts['failed']}")
                failed |= bool(counts['failed'])
            else:
                counts = [value['status'] for value in result[1].values()]
                print(f"Paper benchmark finished | complete={counts.count('complete')} partial={counts.count('partial')} failed={counts.count('failed')}")
                failed |= any(value != 'complete' for value in counts)
        return 2 if failed else 0
    except KeyboardInterrupt:
        print('Stopped; repeat with the same IDs and --resume. Completed vectors remain cached.', file=sys.stderr)
        return 130
    except Exception as error:
        message = str(error) if isinstance(error, PipelineError) else type(error).__name__
        print(f'Operation blocked: {message}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
