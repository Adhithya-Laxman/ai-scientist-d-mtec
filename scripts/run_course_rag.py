#!/usr/bin/env python3
"""Prepare reusable course evidence, solve one baseline paper, grade and time it."""

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path
import os
import re
import sys
from time import perf_counter

from ai_scientist import PipelineError
from ai_scientist.cli import _api_keys
from ai_scientist.progress import logger, progress_log
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json
from ai_scientist_harness.course_rag import FORMATS, _private_path
from ai_scientist_harness.hybrid_rag import EMBEDDING_MODEL, prepare_index, vector_client
from ai_scientist_harness.run import parent_papers, run_harness
from ai_scientist_harness.library import course_collection


async def execute(repo, run_id, from_run, execution, toolkit, *, paper=1, models=None, resume=False,
                  qdrant_url="http://qdrant:6333", visual_encoder=None, prepare_only=False, vectors=None,
                  input_counter=None):
    """One unattended cycle. Content stays inside the local processing pipeline."""
    repo = Path(repo).resolve()
    _identifier(run_id)
    _identifier(from_run)
    parent = repo / "results/pipelines" / from_run
    parent_config = _private_path(repo, parent / "config.json", "results/pipelines")
    config = read_json(parent_config)
    sources = parent_papers(repo, config)
    if type(paper) is not int or not 1 <= paper <= len(sources):
        raise PipelineError("Select an existing paper number in the parent baseline.")
    source = sources[paper - 1]
    paper_id = fingerprint(str(source.relative_to(repo)))[:24]
    prepared_path = parent / "papers" / paper_id / "preprocessed.json"
    require_private(repo, [prepared_path])
    prepared = read_json(prepared_path)
    course = prepared["course"]
    excluded = set(config["sources"].values())
    manifest, index, documents = course_collection(repo, course, excluded, visual_encoder)
    timing = repo / "data/rag/timings" / (run_id + ".json")
    require_private(repo, [timing, timing.with_suffix(".log")])
    timing.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    measure = {"run_id": run_id, "paper_id": paper_id, "from_run": from_run,
               "started_at": datetime.now(timezone.utc).isoformat(), "stages": {}}
    if resume and timing.exists():
        measure["previous_execution"] = read_json(timing)
    with progress_log(timing.with_suffix(".log")):
        logger.info("Course RAG cycle started | run=%s paper=%s materials=%s", run_id, paper_id, len(documents))
        cold = not index.exists()
        phase = perf_counter()
        if vectors is None:
            async with vector_client(qdrant_url) as client:
                indexed = await prepare_index(repo, manifest, index, execution, vectors=client,
                                              excluded_hashes=excluded, visual_encoder=visual_encoder)
        else:
            indexed = await prepare_index(repo, manifest, index, execution, vectors=vectors,
                                          excluded_hashes=excluded, visual_encoder=visual_encoder)
        measure["stages"]["course_index_seconds"] = perf_counter() - phase
        measure.update(course_index_reused=not cold, visual_retrieval=indexed.get("visual_status", "disabled"),
                       course_chunks=indexed["chunks"], course_documents=len(documents))
        write_json(timing, measure)
        if prepare_only:
            measure.update(status="prepared", elapsed_seconds=perf_counter() - started,
                           request_statistics=execution.statistics())
            write_json(timing, measure)
            return index, {}, {}
        plan = repo / "data/rag/plans" / (run_id + ".json")
        require_private(repo, [plan])
        value = {"schema_version": 1, "modules": [{"id": "course-rag-v2", "config": {
            "index": str(index.relative_to(repo)), "qdrant_url": qdrant_url}}]}
        if plan.exists() and read_json(plan) != value:
            raise PipelineError("A run's frozen module plan changed; choose a new run ID.")
        write_json(plan, value)
        phase = perf_counter()
        result = await run_harness(repo, run_id, from_run, "harness-v1-splitonly", execution=execution,
            toolkit=toolkit, papers=[paper], models=models,
            resume=resume and (repo / "results/pipelines" / run_id).exists(), modules_file=plan,
            input_counter=input_counter, module_resources={"course-rag-v2": {"visual_encoder": visual_encoder}})
        measure["stages"]["question_preparation_solve_grade_seconds"] = perf_counter() - phase
        measure.update(status="complete" if all(s["status"] == "complete" for s in result[1].values()) else "partial",
                       elapsed_seconds=perf_counter() - started, finished_at=datetime.now(timezone.utc).isoformat(),
                       request_statistics=execution.statistics())
        write_json(timing, measure)
        write_json(result[0] / "cycle_timing.json", measure)
        logger.info("Course RAG cycle completed | run=%s status=%s elapsed=%.1fs", run_id, measure["status"], measure["elapsed_seconds"])
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--from-run", required=True)
    parser.add_argument("--paper", type=int, default=1)
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--toolkit", type=Path, default=Path("../command_line_scoring"))
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument("--api-key-count", type=int, default=1, help="independent numbered user keys (default: 1); 15 starts/minute each")
    parser.add_argument("--requests-per-minute-per-user", type=float, default=15)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://qdrant:6333"))
    parser.add_argument("--no-visual-embeddings", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        parent = repo / "results/pipelines" / args.from_run / "config.json"
        require_private(repo, [parent])
        options = dict(read_json(parent)["execution"])
        options.update(concurrency=args.concurrency, requests_per_minute=args.requests_per_minute_per_user,
                       request_timeout=args.request_timeout)
        keys = _api_keys(repo, args.api_key_count)
        visual = None
        if not args.no_visual_embeddings:
            from ai_scientist_harness.local_vision import LocalVisualEncoder
            visual = LocalVisualEncoder()
        toolkit = args.toolkit if args.toolkit.is_absolute() else repo / args.toolkit

        async def run():
            limits = repo / "data/rag/rate_limits"
            require_private(repo, [limits])
            async with Execution(keys[0], api_keys=keys[1:], options=RunOptions(**options),
                                 rate_limit_dir=limits) as execution:
                return await execute(repo, args.run_id, args.from_run, execution, toolkit, paper=args.paper,
                    models=args.models, resume=args.resume, qdrant_url=args.qdrant_url,
                    visual_encoder=visual, prepare_only=args.prepare_only)
        directory, statuses, _ = asyncio.run(run())
        print(f"Course RAG finished | output={directory.relative_to(repo)} complete="
              f"{sum(s['status'] == 'complete' for s in statuses.values())}")
        return 0 if not statuses or all(s["status"] == "complete" for s in statuses.values()) else 2
    except KeyboardInterrupt:
        print("Stopped; repeat with --resume to reuse completed work.", file=sys.stderr)
        return 130
    except Exception as error:
        message = str(error) if isinstance(error, PipelineError) else type(error).__name__
        print(f"Operation blocked: {message}. No document contents or credentials were logged.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
