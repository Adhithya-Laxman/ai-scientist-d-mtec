#!/usr/bin/env python3
"""Solve the papers of a finished baseline pipeline run with the LangGraph harness,
grade them with the same frozen guides and judge, and compare against the baseline.

Example (first 10 papers, every model of the baseline run):
  .venv/bin/python scripts/run_harness.py --run-id harness-001 --from-run paired-001 --first 10
Resume after an interruption with the same command plus --resume.
"""

import argparse
import asyncio
from collections import Counter
from pathlib import Path
import sys

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.storage import read_json, require_private

from ai_scientist_harness.graph import VARIANTS
from ai_scientist_harness.modules import REGISTRY
from ai_scientist_harness.run import run_harness


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", help="new harness run ID")
    parser.add_argument("--from-run", help="finished baseline pipeline run to reuse and compare against")
    parser.add_argument("--list-modules", action="store_true", help="list registered module IDs without reading data")
    parser.add_argument("--modules-file", type=Path, help="ordered module ID/configuration plan inside data/rag")
    parser.add_argument("--strategy", choices=sorted(VARIANTS), default="harness-v1")
    parser.add_argument("--harness-c3", action="store_true", help="use separately recorded C3 literal question targeting")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--first", type=int, help="the first N papers of the baseline run")
    selection.add_argument("--papers", nargs="+", type=int, help="paper numbers in the baseline run's order, e.g. 1 2 3")
    parser.add_argument("--models", nargs="+", default=["all"], help="subset of the baseline run's models; default all")
    parser.add_argument("--toolkit", type=Path, default=Path("../command_line_scoring"))
    parser.add_argument("--concurrency", type=int, help="in-flight model requests; default: the baseline run's setting")
    parser.add_argument("--api-key-count", type=int, default=1, help="independent numbered user keys (default: 1); 15 starts/minute each")
    parser.add_argument("--requests-per-minute", type=float, help="request starts per minute per user (max 15); default: baseline's")
    parser.add_argument("--request-timeout", type=float, help="read timeout per attempt in seconds; 0 disables it")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--solve-only", action="store_true",
                        help="save answers without grading; grade later with the same command, --resume and no --solve-only")
    args = parser.parse_args(argv)
    try:
        if args.list_modules:
            print("\n".join(sorted(REGISTRY)))
            return 0
        if not args.run_id or not args.from_run:
            raise PipelineError("--run-id and --from-run are required to run a harness.")
        repo = args.repo.resolve()
        if args.first is not None and args.first < 1:
            raise PipelineError("--first must be at least 1.")
        parent_config = repo / "results/pipelines" / args.from_run / "config.json"
        require_private(repo, [parent_config])
        if not parent_config.is_file():
            raise PipelineError("Select a finished baseline pipeline run with --from-run.")
        options = dict(read_json(parent_config)["execution"])
        for key in ("concurrency", "requests_per_minute"):
            if getattr(args, key) is not None:
                options[key] = getattr(args, key)
        if args.request_timeout is not None:
            options["request_timeout"] = None if args.request_timeout == 0 else args.request_timeout
        toolkit = args.toolkit if args.toolkit.is_absolute() else repo / args.toolkit
        keys = _api_keys(repo, args.api_key_count)

        async def execute():
            limits = repo / "data/rag/rate_limits"
            require_private(repo, [limits])
            async with Execution(keys[0], api_keys=keys[1:], options=RunOptions(**options), rate_limit_dir=limits) as execution:
                return await run_harness(repo, args.run_id, args.from_run, args.strategy, execution=execution,
                                         toolkit=toolkit, papers=args.papers, first=args.first,
                                         models=args.models, resume=args.resume, modules_file=args.modules_file, solve_only=args.solve_only,
                                         harness_c3=args.harness_c3)

        print(f"Harness {args.run_id} ({args.strategy}) on baseline run {args.from_run}; unattended execution starting.", flush=True)
        directory, statuses, summary = asyncio.run(execute())
        counts = Counter(paper["status"] for paper in statuses.values())
        if args.solve_only:
            print(f"Papers: solved={counts['solved']}, failed={counts['failed']}. Grade later with --resume and without --solve-only.")
            return 2 if counts["failed"] else 0
        print(f"Papers: complete={counts['complete']}, partial={counts['partial']}, failed={counts['failed']}.")
        overall = summary.get("ALL MODELS")
        if overall:
            print(f"Pairs graded on both sides: {overall['pairs']}; baseline mean {overall['baseline']:.1f}%, "
                  f"harness mean {overall['harness']:.1f}% ({overall['delta']:+.1f} points).")
        print(f"Comparison: {(directory / 'comparison.md').relative_to(repo)}")
        return 2 if counts["failed"] or counts["partial"] else 0
    except PipelineError as error:
        print(f"Operation blocked: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped; repeat the same command with --resume to reuse completed work.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
