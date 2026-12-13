"""Harness run on top of a finished baseline pipeline run, plus the comparison.

The parent run fixes everything except the solver: the same papers (in its
order), the same model cohort, the same frozen grading guides (copied and
hash-checked), the same judge and toolkit. Only answers are produced anew, so
``comparison.csv`` compares like with like.
"""

from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import asyncio
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
from statistics import mean
from time import perf_counter

from ai_scientist import PipelineError
from ai_scientist.models.registry import get_model
from ai_scientist.pipeline import SCORE_FIELDS, Pipeline, _checkpoint, _replace_csv, _report
from ai_scientist.progress import logger, progress_log
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json

from .graph import VARIANTS
from .modules import load_modules
from .stage import solve_paper

TRACING = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING")
COMPARISON_FIELDS = ("paper_id", "course", "model_key", "baseline_strategy", "harness_strategy",
                     "baseline_score_percent", "harness_score_percent", "delta_points",
                     "baseline_grading_status", "harness_grading_status", "baseline_solver_status",
                     "harness_solver_status", "baseline_tokens", "harness_tokens",
                     "baseline_elapsed_seconds", "harness_elapsed_seconds", "harness_module_ids", "harness_module_plan_id")


def _actual_code():
    from ai_scientist.source_inventory import execution_sources
    return execution_sources(Path(__file__).resolve().parents[1])


def _code():
    from .runtime_revision import logical_code
    return logical_code(_actual_code())


def parent_papers(repo, parent_config):
    """Question sources of the parent run, in the order the parent processed them."""
    if parent_config.get("explicit"):
        return [repo / path for path in parent_config["explicit"]]
    root = repo / "data/organized/questions"
    return sorted(repo / path for path in parent_config["sources"]
                  if (repo / path).is_relative_to(root) and (repo / path).suffix.lower() in {".pdf", ".docx"})


def _inherit_frozen(pipeline, parent_paper, paper_dir):
    """Copy only the frozen preparation and grading guide; never baseline answers or grades."""
    if (paper_dir / "preprocessed.json").exists():
        return
    prepared = _checkpoint(pipeline.repo, parent_paper / "preprocessed.json")
    pipeline.check_guide(parent_paper, prepared)
    names = [f"rubric/{name}" for name in prepared["grading_artifacts"]]
    if (parent_paper / "question_map.json").exists():
        names.append("question_map.json")
    for name in names:
        source, target = parent_paper / name, paper_dir / name
        require_private(pipeline.repo, [source, target])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    # Publish this marker last so an interrupted copy can safely run again.
    _checkpoint(pipeline.repo, paper_dir / "preprocessed.json", prepared)


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _tokens(row):
    values = [_number(row.get("prompt_tokens")), _number(row.get("completion_tokens"))]
    return "" if None in values else sum(values)


def compare(directory, parent_rows, rows, variant):
    """Join baseline and harness scores per (paper, model); summarize only pairs graded on both sides."""
    baseline = {(row["paper_id"], row["model_key"]): row for row in parent_rows}
    table = []
    for row in rows:
        before = baseline.get((row["paper_id"], row["model_key"]))
        if before is None:
            continue
        b, h = _number(before["score_percent"]), _number(row["score_percent"])
        both = before["grading_status"] == "graded" and row["grading_status"] == "graded"
        settings = json.loads(row.get("effective_settings") or "{}")
        table.append({"paper_id": row["paper_id"], "course": row["course"] or before["course"],
                      "model_key": row["model_key"], "baseline_strategy": before["strategy"],
                      "harness_strategy": row["strategy"] or variant,
                      "baseline_score_percent": "" if b is None else b, "harness_score_percent": "" if h is None else h,
                      "delta_points": h - b if both and None not in (b, h) else "",
                      "baseline_grading_status": before["grading_status"], "harness_grading_status": row["grading_status"],
                      "baseline_solver_status": before["solver_status"], "harness_solver_status": row["solver_status"],
                      "baseline_tokens": _tokens(before), "harness_tokens": _tokens(row),
                      "baseline_elapsed_seconds": before["elapsed_seconds"], "harness_elapsed_seconds": row["elapsed_seconds"],
                      "harness_module_ids": json.dumps([m["id"] for m in settings.get("modules", [])]),
                      "harness_module_plan_id": settings.get("module_plan_id", "")})
    _replace_csv(directory / "comparison.csv", COMPARISON_FIELDS, table)
    lines = [f"# Baseline vs {variant}", "",
             "Same papers, models, frozen grading guides and judge as the parent baseline run.",
             "Means use only paper/model pairs graded on both sides; other pairs are counted as coverage gaps.",
             "LLM-judged criteria are noisy: treat small differences with caution.", "",
             "| Model | Pairs graded on both | Baseline mean % | Harness mean % | Mean change (points) | Better / same / worse | Ungraded on one side |",
             "|---|---:|---:|---:|---:|---|---:|"]
    summary = {}
    models = sorted({entry["model_key"] for entry in table})
    for model in models + ["ALL MODELS"]:
        entries = [entry for entry in table if model == "ALL MODELS" or entry["model_key"] == model]
        paired = [entry for entry in entries if entry["delta_points"] != ""]
        gaps = len(entries) - len(paired)
        if paired:
            deltas = [entry["delta_points"] for entry in paired]
            counts = (sum(d > 0.005 for d in deltas), sum(abs(d) <= 0.005 for d in deltas), sum(d < -0.005 for d in deltas))
            summary[model] = {"pairs": len(paired), "baseline": mean(e["baseline_score_percent"] for e in paired),
                              "harness": mean(e["harness_score_percent"] for e in paired), "delta": mean(deltas)}
            lines.append(f"| {model} | {len(paired)} | {summary[model]['baseline']:.1f} | {summary[model]['harness']:.1f} | "
                         f"{summary[model]['delta']:+.1f} | {counts[0]} / {counts[1]} / {counts[2]} | {gaps} |")
        else:
            lines.append(f"| {model} | 0 | – | – | – | – | {gaps} |")
    (directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


async def run_harness(repo, run_id, from_run, variant_name, *, execution, toolkit, papers=None, first=None,
                      models=None, resume=False, input_counter=None, modules_file=None, module_resources=None, solve_only=False, recover_from=None,
                      on_api_complete=None, harness_c3=False, policy=None, course_answer_allowances=None, course_answer_budget_mode=None,
                      course_resource_descriptor=None, course_paper_entry=None, on_unit_ready=None, require_question_locators=False,
                      empirical_data=None, course_export_source=None, excluded_questions=()):
    repo = Path(repo).resolve()
    enabled = [name for name in TRACING if os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}]
    if enabled:
        raise PipelineError("LangSmith/LangChain tracing would upload exam content; unset " + ", ".join(enabled) + ".")
    course_policy = isinstance(policy, dict) and policy.get('schema_version') == 2
    if course_policy:
        from .course_export import validate_export
        from .optimizer_course_runtime import variant_for
        validate_export(repo, policy, frozen_pilot=course_export_source)
        if harness_c3 is not True:
            raise PipelineError('Use C3 for the frozen course policy.')
        expected_variant = variant_for(policy['policy'])
        if variant_name != expected_variant.name:
            raise PipelineError('Keep the frozen course tool and review settings.')
    elif policy is not None:
        from .optimizer import export_winner
        if not isinstance(policy, dict) or not isinstance(policy.get("optimizer_run_id"), str):
            raise PipelineError("Use a frozen optimizer export for the harness policy.")
        if export_winner(repo, policy["optimizer_run_id"]) != policy:
            raise PipelineError("The frozen optimizer policy changed.")
        if harness_c3 != policy["c3"]:
            raise PipelineError("Keep the frozen optimizer C3 condition.")
        if variant_name != policy["policy"]["workflow"]:
            raise PipelineError("Select the frozen optimizer workflow.")
    if not course_policy and variant_name not in VARIANTS:
        raise PipelineError("Unknown harness variant.")
    variant = expected_variant if course_policy else VARIANTS[variant_name]
    if harness_c3 and not course_policy:
        variant = replace(variant, name=variant.name + "-c3", c3=True)
    modules = load_modules(repo, modules_file)
    descriptors = [module.descriptor for module in modules]
    if course_policy and bool(modules) != policy['policy']['condition']['rag']:
        raise PipelineError('The selected RAG condition does not match its actual modules.')
    if modules and not course_policy:
        variant = replace(variant, name=variant.name + "+" + "+".join(module.id for module in modules))
    _identifier(run_id)
    _identifier(from_run)
    if run_id == from_run:
        raise PipelineError("Use a new run ID for the harness; the baseline run stays unchanged.")
    parent = repo / "results/pipelines" / from_run
    require_private(repo, [parent / "config.json", parent / "scores.csv"])
    if not (parent / "config.json").is_file():
        raise PipelineError("Select a finished baseline pipeline run with --from-run.")
    parent_config = read_json(parent / "config.json")
    excluded = set(parent_config.get("sources", {}).values())
    if any(excluded.intersection(getattr(module, "source_hashes", ())) for module in modules):
        raise PipelineError("A course collection contains a question or grading-reference document from the baseline; exclude it and rebuild.")
    toolkit = Path(toolkit).resolve()
    if {name: file_hash(toolkit / name) for name in parent_config["toolkit"] if (toolkit / name).is_file()} != parent_config["toolkit"]:
        raise PipelineError("Use the same scoring toolkit checkout as the baseline run.")
    cohort = parent_config["models"]
    selected_models = cohort if not models or models == ["all"] else models
    if any(model not in cohort for model in selected_models):
        raise PipelineError("Harness models must come from the baseline run's model cohort.")
    sources = parent_papers(repo, parent_config)
    numbers = papers or list(range(1, len(sources) + 1))[: first or None]
    if len(set(numbers)) != len(numbers) or any(not 1 <= n <= len(sources) for n in numbers):
        raise PipelineError(f"Select distinct paper numbers between 1 and {len(sources)}.")
    chosen = [sources[n - 1] for n in numbers]
    if not chosen:
        raise PipelineError("The baseline run lists no question papers.")
    if course_policy:
        from .optimizer_course_resources import verify_resources
        if (not isinstance(course_paper_entry,dict)
                or course_paper_entry.get('config') != str((parent/'config.json').relative_to(repo))):
            raise PipelineError('The effective course parent differs from the approved paper.')
        verify_resources(repo,course_paper_entry,parent_config,modules_file,module_resources,
                         course_resource_descriptor,rag=policy['policy']['condition']['rag'])
        prepared_source = _checkpoint(repo,repo/course_paper_entry['prepared'])['documents']['questions']['source']
        if [str(path.relative_to(repo)) for path in chosen] != [prepared_source]:
            raise PipelineError('The effective course question source differs from its frozen paper.')
    config = {"schema_version": 1, "harness": variant.name, "from_run": from_run,
              "parent_run": {"run_id": from_run, "config_sha256": file_hash(parent / "config.json")},
              "papers": [str(path.relative_to(repo)) for path in chosen], "models": selected_models,
              "author": parent_config["author"], "judge": parent_config["judge"],
              "schema_attempts": parent_config["schema_attempts"], "limits": parent_config["limits"],
              "execution": vars(execution.options), "toolkit": parent_config["toolkit"], "code": _code()}
    if require_question_locators:
        config["require_question_locators"] = True
    if excluded_questions:
        if (not isinstance(excluded_questions, (list, tuple)) or
                any(not isinstance(qid, str) for qid in excluded_questions) or
                len(set(excluded_questions)) != len(excluded_questions)):
            raise PipelineError('Excluded questions must be distinct question IDs.')
        config['excluded_questions'] = list(excluded_questions)
    if variant.calculator:
        from .calculation_tools import descriptor
        config['calculation_tools'] = descriptor()
    config["scheduler"] = {"independent_users": execution.credential_count,
                           "requests_per_minute_per_user": execution.options.requests_per_minute}
    if policy is not None:
        config["optimization"] = policy
    if course_policy:
        try:
            json.dumps(module_resources or {}, allow_nan=False)
        except (TypeError, ValueError):
            raise PipelineError('Course resource overrides need frozen JSON descriptors.') from None
        config['course_resources'] = module_resources or {}
        config['course_answer_allowances'] = course_answer_allowances or {}
        config['course_answer_budget_mode'] = course_answer_budget_mode
        config['course_resource_descriptor'] = course_resource_descriptor
        config['course_paper_entry'] = course_paper_entry
    if empirical_data is not None:
        from .empirical_data import load_data
        load_data(repo, empirical_data)
        config['empirical_data'] = empirical_data
    rates = getattr(execution, 'credential_rates', None)
    if rates is not None and rates != [execution.options.requests_per_minute] * execution.credential_count:
        config['scheduler']['credential_rates'] = rates
    if modules:
        config.update(modules=descriptors, module_plan_id=fingerprint(descriptors), base_strategy=variant_name)
    if parent_config.get("catalogue") is not None:
        config["catalogue"] = parent_config["catalogue"]
    directory = repo / "results/pipelines" / run_id
    recovery = None
    if recover_from:
        _identifier(recover_from)
        if recover_from == run_id:
            raise PipelineError('Use a fresh recovery run ID.')
        from .recovery import RecoveryCalls
        recovery = RecoveryCalls(repo, recover_from, directory, config)
        config['recovery'] = recovery.descriptor
    require_private(repo, [directory / name for name in ("config.json", ".lock", "scores.csv", "comparison.csv",
                                                        "comparison.md", "report.md", "report.html", "status.json", "progress.log")])
    if directory.exists() and not resume:
        raise PipelineError("Harness run exists; repeat the command with --resume or use a new run ID.")
    if resume and not directory.exists():
        raise PipelineError("There is no harness run to resume.")
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((directory / ".lock").open("a+b"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError("This harness run is already running in another process.") from None
        if (directory / "config.json").exists():
            from .resume_configuration import compatible
            if not compatible(read_json(directory / "config.json"), config):
                raise PipelineError("Resume requires the same papers, models, variant, settings and code.")
        else:
            write_json(directory / "config.json", config)
        stack.enter_context(progress_log(directory / "progress.log"))
        logger.info("Harness run started | run=%s parent=%s variant=%s papers=%s models=%s resume=%s",
                    run_id, from_run, variant.name, len(chosen), len(selected_models), resume)
        if course_policy:
            from .optimizer_course_runtime import CoursePipeline
        else:
            CoursePipeline = Pipeline
        pipeline = CoursePipeline(repo, directory, selected_models, toolkit, execution, parent_config["limits"], input_counter,
                            parent_config["author"], parent_config["judge"], parent_config["schema_attempts"])
        pipeline.recovery = recovery
        pipeline.require_question_locators = require_question_locators
        pipeline.empirical_data = empirical_data
        if course_policy:
            pipeline.course_answer_allowances = course_answer_allowances or {}
            pipeline.course_answer_budget_mode = course_answer_budget_mode
        statuses, scores, timings = {}, {}, []
        for position, (number, source) in enumerate(zip(numbers, chosen), 1):
            paper_id = fingerprint(str(source.relative_to(repo)))[:24]
            paper_dir = directory / "papers" / paper_id
            logger.info("Paper step started | paper=%s/%s number=%s id=%s step=harness", position, len(chosen), number, paper_id)
            status = "complete"
            paper_started = perf_counter()
            measurement = {"paper_id": paper_id}
            try:
                parent_paper = parent / "papers" / paper_id
                if not (parent_paper / "preprocessed.json").exists():
                    raise PipelineError("The baseline run has no frozen guide for this paper.")
                paper_dir.mkdir(parents=True, exist_ok=True)
                _inherit_frozen(pipeline, parent_paper, paper_dir)
                prepared = _checkpoint(repo, paper_dir / "preprocessed.json")
                pipeline.check_guide(paper_dir, prepared)
                if excluded_questions:
                    ids = {q['id'] for q in read_json(paper_dir/'rubric/grading.json')['questions']}
                    if not set(excluded_questions) < ids:
                        raise PipelineError('Excluded questions must leave a nonempty known question set.')
                    pipeline.pilot_retry_units = {(model, qid) for model in selected_models
                                                  for qid in ids-set(excluded_questions)}
                phase = perf_counter()
                grading_tasks=[]
                grading_started=None
                def model_ready(model,part):
                    nonlocal grading_started
                    if grading_started is None:grading_started=perf_counter()
                    grading_tasks.append(asyncio.create_task(pipeline.grade(source,paper_dir,prepared,part,
                        model_key=model,finalize=False)))
                try:
                    solved = await solve_paper(pipeline, source, paper_dir, prepared, variant, modules=modules,
                                               policy=policy["policy"] if policy is not None else None,
                        module_resources=module_resources,on_model_ready=None if solve_only else model_ready,
                        on_unit_ready=on_unit_ready)
                    measurement["solving_wall_seconds"] = perf_counter() - phase
                finally:
                    pending=asyncio.gather(*grading_tasks,return_exceptions=True)
                    try:
                        settled=await asyncio.shield(pending)
                    except asyncio.CancelledError:
                        await pending
                        raise
                for result in settled:
                    if isinstance(result,BaseException):raise result
                measurement["solving_and_streaming_grading_wall_seconds"] = perf_counter() - phase
                if (paper_dir / "harness_timing.json").exists():
                    measurement.update(read_json(paper_dir / "harness_timing.json"))
                phase = perf_counter()
                if solve_only:
                    # Answers are checkpointed; the same command with --resume grades them later.
                    statuses[paper_id] = {"paper_id": paper_id, "stage": "harness", "status": "solved", "error_category": ""}
                    _checkpoint(repo, directory / "status.json", {"papers": list(statuses.values())})
                    logger.info("Paper step completed | paper=%s/%s id=%s step=harness status=solved", position, len(chosen), paper_id)
                    continue
                # A replayed harness checkpoint may not have streamed grading tasks.
                await pipeline.grade(source, paper_dir, prepared, solved, finalize=False)
                # Finalization now reuses grades and only compiles local artifacts.
                if on_api_complete is not None:
                    on_api_complete()
                logger.info('Harness API phase completed | paper=%s', paper_id)
                graded = await pipeline.grade(source, paper_dir, prepared, solved)
                measurement["grading_finalize_wall_seconds"] = perf_counter() - phase
                measurement["grading_wall_seconds"] = perf_counter() - (grading_started or phase)
                measurement["solving_grading_overlap"] = grading_started is not None
                scores[paper_id] = graded["scores"]
                if any(row["grading_status"] != "graded" or row["solver_status"] != "success" for row in graded["scores"]):
                    status = "partial"
                statuses[paper_id] = {"paper_id": paper_id, "stage": "harness", "status": status, "error_category": ""}
            except Exception as error:
                statuses[paper_id] = {"paper_id": paper_id, "stage": "harness", "status": "failed",
                                      "error_category": type(error).__name__,
                                      "operational_message": str(error) if isinstance(error, PipelineError) else "Inspect preserved local artifacts."}
                scores[paper_id] = [{**dict.fromkeys(SCORE_FIELDS, ""), "paper_id": paper_id, "model_key": key,
                                     "model_id": get_model(key).MODEL.model_id, "strategy": variant.name,
                                     "solver_status": "unknown", "grading_status": "ungraded",
                                     "error_category": "paper_harness_failed"} for key in selected_models]
            measurement.update(total_wall_seconds=perf_counter() - paper_started, status=statuses[paper_id]["status"])
            timings.append(measurement)
            write_json(directory / "timings.json", {"papers": timings})
            _checkpoint(repo, directory / "status.json", {"papers": list(statuses.values())})
            rows = [row for paper_rows in scores.values() for row in paper_rows]
            _replace_csv(directory / "scores.csv", SCORE_FIELDS, rows)
            _report(directory, list(statuses.values()), rows)
            logger.info("Paper step completed | paper=%s/%s id=%s step=harness status=%s", position, len(chosen),
                        paper_id, statuses[paper_id]["status"])
        if solve_only:
            logger.info("Harness solving completed | solved=%s failed=%s", sum(v["status"] == "solved" for v in statuses.values()),
                        sum(v["status"] == "failed" for v in statuses.values()))
            return directory, statuses, {}
        with (parent / "scores.csv").open(encoding="utf-8", newline="") as stream:
            parent_rows = [row for row in csv.DictReader(stream) if row["model_key"] in selected_models]
        summary = compare(directory, parent_rows, rows, variant.name)
        counts = Counter(row["status"] for row in statuses.values())
        logger.info("Harness run completed | complete=%s partial=%s failed=%s", counts["complete"], counts["partial"], counts["failed"])
        return directory, statuses, summary
