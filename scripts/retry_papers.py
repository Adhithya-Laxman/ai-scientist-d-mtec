#!/usr/bin/env python3
"""Recover failed/partial papers in a new run, preserving successful model work."""

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
import csv
import fcntl
from pathlib import Path
import re
import shutil
import sys

import ai_scientist
from ai_scientist import PipelineError
from ai_scientist.cli import _api_key
from ai_scientist.models.registry import get_model
from ai_scientist.pipeline import Pipeline, SCORE_FIELDS, _checkpoint, _replace_csv, _report
from ai_scientist.progress import logger, progress_log
from ai_scientist.runner import Execution, RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json


def parent_config(repo, run_id):
    _identifier(run_id)
    path = repo / "results/pipelines" / run_id / "config.json"
    require_private(repo, [path])
    value = read_json(path)
    if (not isinstance(value, dict) or value.get("schema_version") != 1
            or not isinstance(value.get("sources"), dict) or not value["sources"]
            or not isinstance(value.get("models"), list) or not value["models"]
            or len(set(value["models"])) != len(value["models"])
            or not isinstance(value.get("limits"), dict) or not isinstance(value.get("execution"), dict)
            or type(value.get("schema_attempts")) is not int or not 1 <= value["schema_attempts"] <= 10
            or set(value.get("toolkit", {})) != {"exam_common.py", "compile_ai_grades.py"}):
        raise PipelineError("Parent pipeline configuration is invalid.")
    for model in [*value["models"], value.get("author"), value.get("judge")]:
        if not isinstance(model, str):
            raise PipelineError("Parent model selection is invalid.")
        get_model(model)
    if get_model(value["author"]).MODEL.vision is not True:
        raise PipelineError("The preprocessing model requires verified image capability.")
    for relative, digest in value["sources"].items():
        if (not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts
                or not any(Path(relative).is_relative_to("data/organized/" + role)
                           for role in ("questions", "solutions", "rubrics"))
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise PipelineError("Parent source metadata is invalid.")
        require_private(repo, [repo / relative])
    if not any(Path(p).is_relative_to("data/organized/questions") for p in value["sources"]):
        raise PipelineError("Parent pipeline has no selected question papers.")
    explicit = value.get("explicit", {})
    if not isinstance(explicit, dict):
        raise PipelineError("Parent paper assignments are invalid.")
    for question, entry in explicit.items():
        if (question not in value["sources"] or not isinstance(entry, dict)
                or not {"questions", "solutions"} <= set(entry) or set(entry) - {"questions", "solutions", "rubrics"}
                or entry["questions"] != question):
            raise PipelineError("Parent paper assignments are invalid.")
        for role, path in entry.items():
            roots = ["data/organized/" + role] + (["data/organized/solutions"] if role == "rubrics" else [])
            if not isinstance(path, str) or path not in value["sources"] or not any(Path(path).is_relative_to(root) for root in roots):
                raise PipelineError("Parent paper assignments are invalid.")
    RunOptions(**value["execution"])
    return value


def inspect_run(repo, run_id):
    """Print only allowlisted operational fields, without visiting source documents."""
    directory = repo / "results/pipelines" / run_id
    require_private(repo, [directory / "status.json", directory / "scores.csv"])
    statuses = _checkpoint(repo, directory / "status.json")["papers"]
    if not isinstance(statuses, list) or any(not isinstance(s, dict)
            or s.get("stage") not in {"preprocess", "baseline", "grade"}
            or s.get("status") not in {"complete", "partial", "failed"} for s in statuses):
        raise PipelineError("Parent paper statuses are invalid.")
    counts = Counter(s["status"] for s in statuses)
    print(f"Parent {run_id}: complete={counts['complete']} partial={counts['partial']} failed={counts['failed']}")
    failed, jobs = set(), 0
    for item in statuses:
        if not re.fullmatch(r"[0-9a-f]{24}", item["paper_id"]):
            raise PipelineError("Parent paper status is invalid.")
        if item["status"] != "failed":
            continue
        failed.add(item["paper_id"])
        message = item.get("operational_message", "")
        match = re.fullmatch(r"(transcribe|rubric|pair|normalize|judge|question-map) structured-output attempts exhausted; raw responses were preserved\.", message)
        cause = match[1] + "_schema_exhausted" if match else "paper_stage_failed"
        print(f"paper={item['paper_id']} action=retry_{item['stage']} cause={cause}")
    if (directory / "scores.csv").exists():
        with (directory / "scores.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["paper_id"] in failed or (row["solver_status"] == "success" and row["grading_status"] == "graded"):
                    continue
                if (not re.fullmatch(r"[0-9a-f]{24}", row["paper_id"])
                        or not re.fullmatch(r"[A-Za-z0-9_:-]{0,128}", row["error_category"])):
                    raise PipelineError("Parent job status is invalid.")
                get_model(row["model_key"])
                if row["error_category"] == "operator_skipped":
                    continue
                action = "retry_grading" if row["solver_status"] == "success" else "retry_solver"
                print(f"paper={row['paper_id']} model={row['model_key']} action={action} cause={row['error_category'] or 'incomplete'}")
                jobs += 1
    print(f"Retry scope: {len(failed)} failed paper(s), {jobs} problem model job(s). Successful jobs are reused.")
    return len(failed) + jobs


def copy_preparation(pipeline, original, target):
    prepared = _checkpoint(pipeline.repo, original / "preprocessed.json")
    pipeline.check_guide(original, prepared)
    if (target / "preprocessed.json").exists():
        if _checkpoint(pipeline.repo, target / "preprocessed.json") != prepared:
            raise PipelineError("Recovery preparation changed.")
        pipeline.check_guide(target, prepared)
        return prepared
    for name in prepared["grading_artifacts"]:
        source, destination = original / "rubric" / name, target / "rubric" / name
        require_private(pipeline.repo, [source, destination])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    _checkpoint(pipeline.repo, target / "preprocessed.json", prepared)
    return prepared


def merge_baseline(pipeline, paper_id, original, replacement):
    """Keep unchanged records byte-for-byte so their grading identities still match."""
    records = list(pipeline.records(original))
    replacements = {record["model_key"]: record for record in pipeline.records(replacement)} if replacement else {}
    run_id = "pipe-" + fingerprint([pipeline.directory.name, paper_id, "retry-merge"])[:64]
    target = pipeline.repo / "results" / run_id
    manifest = {"run_id": run_id, "records": {}, "states": {}}
    for old in records:
        baseline = replacement if old["model_key"] in replacements else original
        record = replacements.get(old["model_key"], old)
        state = pipeline.state(baseline, record)
        name = record["job_id"] + ".json"
        job, settings = target / "jobs" / name, target / "states" / name
        require_private(pipeline.repo, [job, settings])
        # A derived snapshot retains original run IDs; it is not an executable RunStore.
        write_json(job, record)
        write_json(settings, state)
        manifest["records"][name] = file_hash(job)
        manifest["states"][name] = file_hash(settings)
    require_private(pipeline.repo, [target / "config.json"])
    write_json(target / "config.json", {"derived": "failed_job_recovery", "original": original,
                                       "replacement": replacement})
    return manifest


async def retry_pipeline(repo, from_run, run_id, *, toolkit, execution, input_counter=None, resume=False):
    repo = Path(repo).resolve()
    _identifier(from_run)
    _identifier(run_id)
    if from_run == run_id:
        raise PipelineError("Recovery requires a distinct new run ID.")
    parent, directory = (repo / "results/pipelines" / name for name in (from_run, run_id))
    require_private(repo, [parent / "config.json", parent / ".lock", directory / "config.json", directory / ".lock"])
    with ExitStack() as stack:
        parent_lock = stack.enter_context((parent / ".lock").open("r+b"))
        try:
            fcntl.flock(parent_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError("The parent pipeline is still running; let it finish or interrupt it first.") from None
        previous = parent_config(repo, from_run)
        for relative, expected in previous["sources"].items():
            path = repo / relative
            require_private(repo, [path])
            if file_hash(path) != expected:
                raise PipelineError("Recovery requires unchanged source documents.")
        for name, expected in previous["toolkit"].items():
            if Path(name).name != name or file_hash(Path(toolkit) / name) != expected:
                raise PipelineError("Recovery requires the original scoring toolkit.")
        code_root = Path(ai_scientist.__file__).parent
        reference_path = parent / "artificial_analysis.json"
        require_private(repo, [reference_path, directory / "artificial_analysis.json"])
        reference = _checkpoint(repo, reference_path) if reference_path.exists() else None
        config = {**previous, "execution": vars(execution.options),
                  "code": {str(p.relative_to(code_root)): file_hash(p) for p in code_root.rglob("*.py")},
                  "parent_run": {"run_id": from_run, "config_sha256": file_hash(parent / "config.json"),
                                 "mode": "failed-and-partial"},
                  "recovery_script_sha256": file_hash(Path(__file__)),
                  "reference_sha256": file_hash(reference_path) if reference else None}
        if directory.exists() and not resume:
            raise PipelineError("Recovery run exists; use --resume or a new run ID.")
        if resume and not directory.exists():
            raise PipelineError("No recovery run exists to resume.")
        directory.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context((directory / ".lock").open("a+b"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError("This recovery is already running.") from None
        if (directory / "config.json").exists():
            if read_json(directory / "config.json") != config:
                raise PipelineError("Recovery resume requires matching parent, code and settings.")
        else:
            write_json(directory / "config.json", config)
        if reference is not None:
            target_reference = directory / "artificial_analysis.json"
            if target_reference.exists() and file_hash(target_reference) != config["reference_sha256"]:
                raise PipelineError("Recovery reference snapshot changed.")
            shutil.copyfile(reference_path, target_reference)
        require_private(repo, [directory / name for name in ("progress.log", "status.json", "scores.csv", "report.md", "report.html")])
        stack.enter_context(progress_log(directory / "progress.log"))
        pipeline = Pipeline(repo, directory, previous["models"], toolkit, execution, previous["limits"],
                            input_counter, previous["author"], previous["judge"], previous["schema_attempts"])
        inventory = {role: [repo / p for p in previous["sources"] if Path(p).is_relative_to("data/organized/" + role)]
                     for role in ("questions", "solutions", "rubrics")}
        statuses, rows = [], []
        logger.info("Recovery started | parent=%s run=%s papers=%s", from_run, run_id, len(inventory["questions"]))
        for source in inventory["questions"]:
            paper_id = fingerprint(str(source.relative_to(repo)))[:24]
            original, target = (root / "papers" / paper_id for root in (parent, directory))
            step = "preprocess"
            try:
                marker = target / "retry_completed.json"
                require_private(repo, [marker, original / "preprocessed.json", original / "baseline.json"])
                target.mkdir(parents=True, exist_ok=True)
                if marker.exists():
                    if _checkpoint(repo, marker) != {"status": "solver_retry_finished"}:
                        raise PipelineError("Recovery checkpoint changed.")
                else:
                    if (original / "preprocessed.json").exists():
                        prepared = copy_preparation(pipeline, original, target)
                    else:
                        entry = previous.get("explicit", {}).get(str(source.relative_to(repo)))
                        prepared = await pipeline.preprocess(source, target, inventory,
                            {role: repo / path for role, path in entry.items()} if entry else None)
                    step = "baseline"
                    if (original / "baseline.json").exists():
                        baseline = _checkpoint(repo, original / "baseline.json")
                        records = list(pipeline.records(baseline))
                        for record in records:
                            pipeline.state(baseline, record)
                        retry = [r["model_key"] for r in records if r["status"] != "success"
                                 and r["error_category"] != "operator_skipped"]
                        replacement = None
                        if retry:
                            work = directory / "solver_retries" / paper_id
                            copy_preparation(pipeline, target, work)
                            worker = Pipeline(repo, directory, retry, toolkit, execution, previous["limits"],
                                              input_counter, previous["author"], previous["judge"], previous["schema_attempts"])
                            logger.info("Solver retry started | paper=%s models=%s", paper_id, ",".join(retry))
                            replacement = await worker.baseline(source, work, prepared)
                        for index, record in enumerate(records, 1):
                            grade = original / "grades" / f"Exam{index:06d}.json"
                            require_private(repo, [grade])
                            if record["model_key"] not in retry and grade.exists():
                                saved = _checkpoint(repo, grade)
                                if saved.get("result") is not None:
                                    _checkpoint(repo, target / "grades" / grade.name, saved)
                        baseline = merge_baseline(pipeline, paper_id, baseline, replacement)
                        _checkpoint(repo, target / "baseline.json", baseline)
                    else:
                        logger.info("Paper retry started | paper=%s step=baseline models=%s", paper_id, len(pipeline.models))
                        await pipeline.baseline(source, target, prepared)
                    _checkpoint(repo, marker, {"status": "solver_retry_finished"})
                prepared = _checkpoint(repo, target / "preprocessed.json")
                pipeline.check_guide(target, prepared)
                baseline = _checkpoint(repo, target / "baseline.json")
                step = "grade"
                graded = await pipeline.grade(source, target, prepared, baseline)
                rows.extend(graded["scores"])
                partial = any(r["solver_status"] != "success" or r["grading_status"] != "graded" for r in graded["scores"])
                statuses.append({"paper_id": paper_id, "stage": step, "status": "partial" if partial else "complete", "error_category": ""})
            except Exception as error:
                statuses.append({"paper_id": paper_id, "stage": step, "status": "failed",
                                 "error_category": type(error).__name__,
                                 "operational_message": str(error) if isinstance(error, PipelineError) else "Inspect preserved local artifacts."})
                rows.extend({**dict.fromkeys(SCORE_FIELDS, ""), "paper_id": paper_id, "model_key": key,
                             "model_id": get_model(key).MODEL.model_id, "solver_status": "not_run",
                             "grading_status": "ungraded", "error_category": "paper_" + step + "_failed"}
                            for key in pipeline.models)
            _checkpoint(repo, directory / "status.json", {"papers": statuses})
            _replace_csv(directory / "scores.csv", SCORE_FIELDS, rows)
            _report(directory, statuses, rows, reference)
            markdown = directory / "report.md"
            markdown.write_text(markdown.read_text().replace("Grading recovery from ", "Failed-job recovery from ", 1)
                .replace("frozen solver answers and completed grades were reused.",
                         "successful answers and grades were reused; failed jobs were retried.", 1), encoding="utf-8")
            logger.info("Paper recovery completed | paper=%s status=%s", paper_id, statuses[-1]["status"])
        return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--from-run", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--run", action="store_true", help="execute retries; default is operational preview only")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--toolkit", type=Path, default=Path("../command_line_scoring"))
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--requests-per-minute", type=float)
    parser.add_argument("--request-timeout", type=float, help="seconds per response; 0 disables timeout")
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        if args.resume and not args.run:
            raise PipelineError("--resume requires --run.")
        previous = parent_config(repo, args.from_run)
        if args.run:
            if args.run_id is None:
                raise PipelineError("--run requires --run-id for a new recovery snapshot.")
            _identifier(args.run_id)
        if not inspect_run(repo, args.from_run):
            print("No retryable failures remain; no pipeline was started.")
            return 0
        if not args.run:
            print("Preview only: no documents read, no credentials loaded, no network requests. Add --run --run-id <new-id>.")
            return 0
        options = dict(previous["execution"])
        if args.resume:
            config_path = repo / "results/pipelines" / args.run_id / "config.json"
            require_private(repo, [config_path])
            options = dict(read_json(config_path)["execution"])
        for key in ("concurrency", "requests_per_minute", "request_timeout"):
            if getattr(args, key) is not None:
                options[key] = None if key == "request_timeout" and getattr(args, key) == 0 else getattr(args, key)
        options = RunOptions(**options)
        require_private(repo, [repo/'data/rag/rate_limits'])
        async def execute():
            async with Execution(_api_key(repo), options=options,
                                 rate_limit_dir=repo/'data/rag/rate_limits') as execution:
                return await retry_pipeline(repo, args.from_run, args.run_id, toolkit=repo / args.toolkit,
                                            execution=execution, resume=args.resume)
        directory = asyncio.run(execute())
        counts = Counter(s["status"] for s in _checkpoint(repo, directory / "status.json")["papers"])
        print(f"Recovery finished: complete={counts['complete']} partial={counts['partial']} failed={counts['failed']}")
        print(f"Local report: {directory.relative_to(repo)}/report.html")
        return 2 if counts["failed"] or counts["partial"] else 0
    except PipelineError as error:
        print(f"Operation blocked: {error}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError):
        print("Recovery metadata or local files are unavailable/invalid; existing files were preserved.", file=sys.stderr)
    except KeyboardInterrupt:
        print("Stopped; repeat the same command with --resume. Completed work was preserved.", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
