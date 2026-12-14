"""Single CLI for local preparation, approval, and shared model execution."""

import argparse
import asyncio
from collections import Counter
import csv
from datetime import datetime, timezone
import os
import shlex
from pathlib import Path
import subprocess
import sys
import uuid

from . import PipelineError
from .documents import approve, prepare
from .models.registry import MODELS
from .runner import Execution, RunOptions, run
from .storage import read_json, require_private


def _parser():
    parser = argparse.ArgumentParser(prog="ai-scientist")
    parser.add_argument("--repo", type=Path, help="Git repository root; defaults to the current checkout")
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="list reviewed adapters and vision capability")
    models.add_argument("--live", action="store_true", help="read the gateway catalogue and show current eligible chat models")
    pipeline = commands.add_parser("pipeline", help="unattended preprocess/baseline/grade/all; no human gates")
    pipeline.add_argument("stage", choices=("preprocess", "baseline", "grade", "all"))
    pipeline.add_argument("--run-id", required=True)
    pipeline.add_argument("--resume", action="store_true")
    pipeline.add_argument("--from-run", help="grade a preserved run in a new run ID; reuse completed grades and retry failures")
    pipeline.add_argument("--models", nargs="+", default=["all"])
    pipeline.add_argument("--author", default="qwen3.8-27b")
    pipeline.add_argument("--judge", default="qwen3.8-27b")
    pipeline.add_argument("--limits-file", type=Path, default=Path("data/deployment_limits.all.json"))
    pipeline.add_argument("--toolkit", type=Path, default=Path("../command_line_scoring"))
    pipeline.add_argument("--papers-file", type=Path, help="optional private JSON array of question/solution/rubric paths")
    pipeline.add_argument("--concurrency", type=int, default=3)
    pipeline.add_argument("--requests-per-minute", type=float, default=10)
    pipeline.add_argument("--max-attempts", type=int, default=3)
    pipeline.add_argument("--schema-attempts", type=int, default=3)
    pipeline.add_argument("--request-timeout", type=float, default=3600, help="seconds per response; 0 disables the read timeout")
    pipeline.add_argument("--remote-tokenizer", action="store_true", help="verify each request with the deployment's /v1/tokenize endpoint instead of local assets")
    pipeline.add_argument("--strict-preflight", action="store_true", help="block providers lacking exact tokenization instead of using a labelled provider-enforced budget")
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
            selected = MODELS
            if args.live:
                import httpx
                from .models.catalogue import URL, selection
                response = httpx.get(URL, timeout=30, follow_redirects=False)
                response.raise_for_status()
                catalogue = selection(response.json(), ["all"])
                selected = {key: MODELS[key] for key in catalogue["selected"]}
                print(f"Catalogue: {len(catalogue['entries'])} entries; {len(selected)} selected; "
                      f"{len(catalogue['excluded'])} excluded. Chat compatibility still requires execution.")
            for index, (key, module) in enumerate(selected.items(), 1):
                vision = {True: "yes", False: "no", None: "unverified"}[module.MODEL.vision]
                print(f"{index}. {key}\tvision={vision}\t{module.MODEL.model_id}")
            return 0
        if args.repo is None:
            result = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
            if result.returncode:
                raise PipelineError("Run from the project checkout or specify --repo.")
            repo = Path(result.stdout.strip())
        else:
            repo = args.repo.resolve()
        if args.command == "pipeline":
            from .pipeline import execute_pipeline
            limits_path = args.limits_file if args.limits_file.is_absolute() else repo / args.limits_file
            if args.remote_tokenizer:
                limits = {"schema_version": 1, "models": {}}
            else:
                require_private(repo, [limits_path])
                limits = read_json(limits_path)
            if set(limits) != {"schema_version", "models"} or limits["schema_version"] != 1 or not isinstance(limits["models"], dict):
                raise PipelineError("Deployment limits file must contain schema_version 1 and models.")
            toolkit = args.toolkit if args.toolkit.is_absolute() else repo / args.toolkit
            papers_file = (args.papers_file if args.papers_file.is_absolute() else repo / args.papers_file) if args.papers_file else None
            require_private(repo, [repo/'data/rag/rate_limits'])
            async def unattended():
                async with Execution(_api_key(repo),
                    options=RunOptions(args.concurrency, args.requests_per_minute, args.max_attempts,
                                       None if args.request_timeout == 0 else args.request_timeout, args.remote_tokenizer,
                                       args.remote_tokenizer and not args.strict_preflight),
                    rate_limit_dir=repo/'data/rag/rate_limits') as execution:
                    return await execute_pipeline(repo, args.stage, args.run_id, args.models, toolkit=toolkit,
                        execution=execution, deployment_limits=limits["models"], resume=args.resume,
                        author=args.author, judge=args.judge, schema_attempts=args.schema_attempts, papers_file=papers_file,
                        reference_key=_api_key(repo, "ARTIFICIAL_ANALYSYS_KEY") or _api_key(repo, "ARTIFICIAL_ANALYSIS_API_KEY"),
                        from_run=args.from_run)
            print(f"Pipeline {args.run_id}: {args.stage}; unattended execution starting.", flush=True)
            directory = asyncio.run(unattended())
            status = read_json(directory / "status.json")["papers"]
            counts = Counter(paper["status"] for paper in status)
            print(f"Papers: complete={counts['complete']}, partial={counts['partial']}, failed={counts['failed']}.")
            ungraded = False
            if args.stage in {"grade", "all"}:
                with (directory / "scores.csv").open(encoding="utf-8", newline="") as stream:
                    ungraded = any(row["grading_status"] != "graded" or row["solver_status"] != "success" for row in csv.DictReader(stream))
            print(f"Local pipeline output: {directory.relative_to(repo)}")
            return 2 if counts["failed"] or counts["partial"] or ungraded else 0
        elif args.command == "setup":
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
                rate_limit_dir=repo/'data/rag/rate_limits',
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


def _api_keys(repo, count):
    """Select distinct numbered credentials without exposing their values."""
    if type(count) is not int or count < 1:
        raise PipelineError("API key count must be a positive integer.")
    keys = []
    for number in range(1, count + 1):
        name = "SWISSAI_RESEARCH_API_KEY" + (str(number) if number > 1 else "")
        value = _api_key(repo, name)
        if not value or "\n" in value or "\r" in value:
            raise PipelineError(f"Configure {name} locally before requesting {count} keys.")
        if value in keys:
            raise PipelineError("Selected keys must be distinct and belong to independently limited users.")
        keys.append(value)
    return keys


def _api_key(repo, name="SWISSAI_RESEARCH_API_KEY"):
    """Read one literal credential; never execute shell code from an environment file."""
    value = os.environ.get(name)
    path = repo / ".env"
    if value or not path.is_file():
        return value
    require_private(repo, [path])
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = shlex.split(line, comments=True)
        if fields[:1] == ["export"]:
            fields = fields[1:]
        if len(fields) == 1 and fields[0].startswith(name + "="):
            value = fields[0].split("=", 1)[1]
    return value
