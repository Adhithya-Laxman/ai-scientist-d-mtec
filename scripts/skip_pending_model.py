#!/usr/bin/env python3
"""Record an operator skip for one pending solver in an interrupted single-paper run."""

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import sys

from ai_scientist import PipelineError
from ai_scientist.results import FIELDS, RunStore
from ai_scientist.scoring import _identifier
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private, write_json


def skip_pending(repo, run_id, model_key):
    _identifier(run_id)
    directory = repo / "results/pipelines" / run_id
    config_path, lock_path = directory / "config.json", directory / ".lock"
    require_private(repo, [config_path, lock_path])
    with lock_path.open("r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PipelineError("Interrupt the pipeline with Ctrl+C before skipping a model.") from None
        parent = read_json(config_path)
        if model_key not in parent["models"]:
            raise PipelineError("The model is not in this run's frozen selection.")
        questions = [path for path in parent["sources"]
                     if Path(path).is_relative_to("data/organized/questions")]
        # shortcut: single-paper recovery only; add explicit paper selection before supporting batches.
        if len(questions) != 1:
            raise PipelineError("This helper requires a single-paper pipeline run.")
        paper_id = fingerprint(questions[0])[:24]
        checkpoint = directory / "papers" / paper_id / "baseline.json"
        require_private(repo, [checkpoint])
        if checkpoint.exists():
            raise PipelineError("Baseline already finished; there is no pending solver to skip.")
        solver_id = "pipe-" + fingerprint([run_id, paper_id, "baseline"])[:64]
        solver_config_path = repo / "results" / solver_id / "config.json"
        require_private(repo, [solver_config_path])
        config = read_json(solver_config_path)
        if (config["strategy"] != "structured-baseline-v1" or len(config["documents"]) != 1
                or config["documents"][0]["source_path"] != questions[0]):
            raise PipelineError("The solver configuration does not match the pending paper.")
        document = config["documents"][0]
        model = next(model for model in config["models"] if model["key"] == model_key)
        entries = [entry for entry in config["budgets"]
                   if entry["model_key"] == model_key and entry["paper_fingerprint"] == document["fingerprint"]]
        if len(entries) != 1:
            raise PipelineError("A unique frozen model budget is required.")
        budget = {key: value for key, value in entries[0].items() if key not in {"model_key", "paper_fingerprint"}}
        job_id = fingerprint({"paper": document["fingerprint"], "model": model,
                              "strategy": config["strategy"], "prompt": config["prompt"], "budget": budget})
        store = RunStore(repo, solver_id, config, resume=True)
        try:
            if job_id in store.records:
                return "Already recorded; existing model result preserved. Resume the pipeline normally."
            provenance = {"actor": "operator_cli", "reason": "operator_requested",
                          "at_utc": datetime.now(timezone.utc).isoformat(),
                          "pipeline_config_sha256": file_hash(config_path)}
            record = {**dict.fromkeys(FIELDS, ""), "run_id": solver_id, "job_id": job_id,
                      "document_id": document["document_id"], "source_path": document["source_path"],
                      "model_key": model_key, "model_id": model["model_id"], "strategy": config["strategy"],
                      "status": "skipped", "error_category": "operator_skipped",
                      "attempt_count": store.started.get(job_id, 0), "elapsed_seconds": None,
                      "prompt_tokens": None, "completion_tokens": None}
            requested = document["input_mode"]
            if requested == "dual":
                requested = "images" if model["vision"] is True else "markdown"
            state = {"requested_input_mode": requested, "effective_input_mode": "",
                     "adaptations": budget.get("adaptations", []), "effective_settings": {},
                     "budget": budget, "operator_skip": provenance}
            state_path = store.directory / "states" / (job_id + ".json")
            require_private(repo, [state_path])
            write_json(state_path, state)
            store.event({"event": "operator_skip", "job_id": job_id, "model_key": model_key, **provenance})
            store.save(record)
        finally:
            store.close()
    return "Recorded operator_skipped; completed results and original configurations preserved. Resume the pipeline normally."


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args(argv)
    try:
        print(skip_pending(args.repo.resolve(), args.run_id, args.model))
        return 0
    except PipelineError as error:
        print(f"Operation blocked: {error}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        print("Skip failed: required run metadata is missing or invalid; inspect locally before resuming.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
