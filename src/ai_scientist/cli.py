"""Single CLI for local preparation, approval, and shared model execution."""

import argparse
import asyncio
from collections import Counter
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import uuid

from . import PipelineError
from .documents import approve, prepare
from .models.registry import MODELS
from .runner import RunOptions, run
from .storage import read_json


def _parser():
    parser = argparse.ArgumentParser(prog="ai-scientist")
    parser.add_argument("--repo", type=Path, help="Git repository root; defaults to the current checkout")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="list the frozen model selection and vision capability")
    setup = commands.add_parser("setup", help="create selected/all limits profiles using public metadata and tokenizer/processor files only")
    setup.add_argument("--models", nargs="+", default=["qwen3-8b"])
    setup.add_argument("--output", type=Path, default=Path("data/deployment_limits.json"))
    scoring = commands.add_parser("scoring", help="local submission export and human marking; no model calls")
    scoring_commands = scoring.add_subparsers(dest="scoring_command", required=True)
    export = scoring_commands.add_parser("export", help="freeze anonymous answer PDFs from recorded runs")
    export.add_argument("--run-id", nargs="+", required=True)
    export.add_argument("--batch-id", required=True)
    for operation in ("template", "compile"):
        command = scoring_commands.add_parser(operation, help="offline human marking; no rubric/model uploads")
        command.add_argument("--workspace", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--toolkit", type=Path, required=True)
        if operation == "template":
            command.add_argument("--output", type=Path, required=True)
        else:
            command.add_argument("--marks", type=Path, required=True)
            command.add_argument("--output-dir", type=Path, required=True)
            command.add_argument("--reviewed-conversions", action="store_true")
            command.add_argument("--require-complete", action="store_true")
    for name in ("prepare", "approve", "run"):
        command = commands.add_parser(name, help={
            "prepare": "create local candidate Markdown/page images; never sends requests",
            "approve": "attest that selected originals are question-only and preparation is faithful",
            "run": "submit approved papers through the shared model runner",
        }[name])
        command.add_argument("--input", type=Path, nargs="+", action="extend", required=True)
        if name == "approve":
            command.add_argument("--reviewed-conversion", action="store_true", help="attest local review of a flagged conversion")
        if name == "run":
            command.add_argument("--models", nargs="+", default=["all"], metavar="KEY")
            command.add_argument("--run-id")
            command.add_argument("--resume", action="store_true")
            command.add_argument("--concurrency", type=int, default=3)
            command.add_argument("--requests-per-minute", type=float, default=10)
            command.add_argument("--max-attempts", type=int, default=3)
            command.add_argument("--limits-file", type=Path, help="local verified deployment limits and tokenizer paths")
            command.add_argument("--strategy", choices=("baseline", "question-types"), default="baseline")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "models":
            for key, module in MODELS.items():
                vision = {True: "yes", False: "no", None: "unverified"}[module.MODEL.vision]
                print(f"{key}\tvision={vision}\t{module.MODEL.model_id}")
            return 0
        if args.repo is None:
            result = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
            if result.returncode:
                raise PipelineError("Run from the project checkout or specify --repo.")
            repo = Path(result.stdout.strip())
        else:
            repo = args.repo.resolve()
        if args.command == "setup":
            from .deployment_setup import configure
            output = args.output if args.output.is_absolute() else repo / args.output
            directory = configure(repo, args.models, output)
            profiles = read_json(directory)["models"]
            ready = [key for key, profile in profiles.items() if profile["verified"]]
            visual = [key for key, profile in profiles.items() if profile["image_counting_verified"]]
            print(f"Deployment limits: {directory.relative_to(repo)}")
            print(f"Verified profiles: {', '.join(ready) or 'none'}; image counting verified: {', '.join(visual) or 'none'}.")
            print(f"Unverified profiles remain blocked: {len(profiles) - len(ready)}. See the companion .evidence.json for reasons.")
            print("Public tokenizer metadata only; no model weights, credentials, papers or inference requests were used.")
        elif args.command == "scoring":
            from .scoring import compile_marks, export_submissions, marking_template
            if args.scoring_command == "export":
                directory = export_submissions(repo, args.run_id, args.batch_id)
            elif args.scoring_command == "template":
                directory = marking_template(repo, args.workspace, args.config, args.toolkit, args.output)
            else:
                directory = compile_marks(repo, args.workspace, args.config, args.toolkit, args.marks,
                                          args.output_dir, reviewed=args.reviewed_conversions,
                                          require_complete=args.require_complete)
            print(f"Local scoring output: {directory.relative_to(repo)}")
        elif args.command == "prepare":
            for source in args.input:
                directory = prepare(source, repo)
                print(f"Prepared for local review: {directory.relative_to(repo)}")
                conversion = read_json(directory / "metadata.json").get("conversion", {})
                print("Conversion checks: " + ("passed" if conversion.get("ready") else "local review required"))
        elif args.command == "approve":
            for source in args.input:
                directory = approve(source, repo, reviewed_conversion=args.reviewed_conversion)
                print(f"Approved question-only input and conversion fidelity: {directory.name}")
        else:
            if args.resume and not args.run_id:
                raise PipelineError("Use --run-id with --resume.")
            run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
            limits = read_json(args.limits_file) if args.limits_file else {"schema_version": 1, "models": {}}
            if set(limits) != {"schema_version", "models"} or limits["schema_version"] != 1 or not isinstance(limits["models"], dict):
                raise PipelineError("Deployment limits file must contain schema_version 1 and models.")
            print(f"Run {run_id}: starting approved-input checks and model execution.", flush=True)
            from .strategies import baseline, question_types
            directory = asyncio.run(run(
                args.input, args.models, repo=repo, run_id=run_id, resume=args.resume,
                api_key=os.environ.get("SWISSAI_RESEARCH_API_KEY"),
                options=RunOptions(args.concurrency, args.requests_per_minute, args.max_attempts),
                deployment_limits=limits["models"],
                strategy=question_types if args.strategy == "question-types" else baseline,
            ))
            with (directory / "responses.csv").open(encoding="utf-8", newline="") as stream:
                counts = Counter(row["status"] for row in csv.DictReader(stream))
            print("Results: " + ", ".join(f"{status}={counts[status]}" for status in ("success", "incomplete", "unsupported_input", "error")))
            print(f"Run finished. Local results: {directory.relative_to(repo) / 'responses.csv'}")
            return 2 if counts["error"] or counts["incomplete"] or (counts["unsupported_input"] and not counts["success"]) else 0
        return 0
    except PipelineError as error:
        print(f"Operation blocked: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Resume using the same run ID, inputs, models, and options.", file=sys.stderr)
        return 130
    except Exception as error:
        # Third-party exception messages can contain document text or response bodies.
        print(f"Operation failed ({type(error).__name__}); document contents were not logged.", file=sys.stderr)
        return 1
