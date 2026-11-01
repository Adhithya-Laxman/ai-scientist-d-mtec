#!/usr/bin/env python3
"""Run explicit or hardcoded question/solution pairs through the shared pipeline."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess
import sys

from ai_scientist import PipelineError
from ai_scientist.preparation import document_source
from ai_scientist.runner import RunOptions
from ai_scientist.scoring import _identifier
from ai_scientist.storage import fingerprint, read_json, require_private, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--question", type=Path)
    parser.add_argument("--solution", type=Path)
    parser.add_argument("--rubric", type=Path)
    parser.add_argument("--papers-file", type=Path, default=Path("data/pipeline/hardcoded/tree-605b7493.json"))
    papers = parser.add_mutually_exclusive_group()
    papers.add_argument("--paper", type=int, help="one-based entry number; omit to select the full hardcoded list")
    papers.add_argument("--papers", nargs="+", type=int, help="explicit one-based entry numbers, e.g. 1 2 3 4 5 6")
    parser.add_argument("--run", action="store_true", help="execute preprocessing, solving, grading and reporting; default is selection only")
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--resume", action="store_true", help="resume the same frozen selection and pipeline; requires --run")
    parser.add_argument("--concurrency", type=int, help="maximum in-flight model requests; default 3")
    parser.add_argument("--request-timeout", type=float, help="read timeout in seconds per attempt; default 3600; 0 disables it")
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        _identifier(args.run_id)
        options = {key: getattr(args, key) for key in ("concurrency", "request_timeout") if getattr(args, key) is not None}
        RunOptions(**{key: None if key == "request_timeout" and value == 0 else value for key, value in options.items()})
        if bool(args.question) != bool(args.solution) or args.rubric and not args.question:
            raise PipelineError("Supply both --question and --solution.")
        if args.resume and not args.run:
            raise PipelineError("--resume requires --run.")
        request = {"paper": args.paper, **(
            {role: str((repo / path).absolute()) for role, path in
             (("questions", args.question), ("solutions", args.solution), ("rubrics", args.rubric)) if path is not None}
            if args.question else {"papers_file": str((repo / args.papers_file).absolute())})}
        if args.papers is not None:
            if len(set(args.papers)) != len(args.papers) or any(number < 1 for number in args.papers):
                raise PipelineError("Select distinct positive paper numbers.")
            request["papers"] = args.papers
        directory = repo / "data/pipeline/paper_sets" / args.run_id
        manifest = directory / "papers.json"
        report = directory / "selection.json"
        require_private(repo, [manifest, report])
        if directory.exists():
            entries, selection = read_json(manifest), read_json(report)
            if (selection.get("request") != request
                    or selection.get("papers_fingerprint") != fingerprint(entries)):
                raise PipelineError("Frozen selection changed; use a new run ID.")
        else:
            if args.resume:
                raise PipelineError("There is no frozen selection to resume.")
            if args.question:
                if args.paper is not None or args.papers is not None:
                    raise PipelineError("Use paper numbers with the hardcoded list, or supply explicit paths.")
                selected = [(1, {role: repo / path for role, path in (("questions", args.question),
                            ("solutions", args.solution), ("rubrics", args.rubric)) if path is not None})]
                selection = {"matching": "explicit", "skipped": [], "unused_references": []}
            else:
                source = repo / args.papers_file
                require_private(repo, [source])
                selected = read_json(source)
                if (not isinstance(selected, list) or not selected or any(
                        not isinstance(entry, dict) or not {"questions", "solutions"} <= set(entry)
                        or set(entry) - {"questions", "solutions", "rubrics"}
                        or any(not isinstance(value, str) or not value for value in entry.values())
                        for entry in selected)):
                    raise PipelineError("The hardcoded list needs question/solution paths and optional rubric paths.")
                numbers = args.papers if args.papers is not None else (
                    [args.paper] if args.paper is not None else range(1, len(selected) + 1))
                if any(not 1 <= number <= len(selected) for number in numbers):
                    raise PipelineError("Paper number is outside the hardcoded list.")
                selected = [(number, {role: repo / path for role, path in selected[number - 1].items()})
                            for number in numbers]
                selection = {"matching": "hardcoded_manifest", "source_manifest": str(source.relative_to(repo)),
                             "skipped": [], "unused_references": []}
            available = []
            for index, entry in selected:
                try:
                    valid = {role: str(document_source(path, repo, role).relative_to(repo))
                             for role, path in entry.items()}
                    available.append((index, valid))
                except (PipelineError, OSError):
                    selection["skipped"].append({"index": index, "reason": "source_unavailable_or_disallowed"})
            counts = {role: Counter((repo / entry[role]).resolve() for _, entry in available)
                      for role in ("questions", "solutions")}
            entries = []
            for index, entry in available:
                if any(counts[role][(repo / entry[role]).resolve()] != 1 for role in counts):
                    selection["skipped"].append({"index": index, "reason": "duplicate_assignment"})
                else:
                    entries.append(entry)
            selection.update(request=request, papers_fingerprint=fingerprint(entries),
                             reference_validation="pending_pipeline_preprocessing", selected_count=len(entries))
            directory.mkdir(parents=True)
            write_json(manifest, entries)
            write_json(report, selection)
        print(f"Selected {len(entries)} question–solution pair(s); skipped {len(selection['skipped'])} question candidate(s).")
        print(f"Private paper list: {manifest.relative_to(repo)}")
        print(f"Private selection report: {report.relative_to(repo)}")
        if not entries:
            raise PipelineError("No runnable question–solution pairs were selected.")
        if not args.run:
            print("No document contents read; no network requests made. Add --run to execute.")
            return 0
        command = [sys.executable, "-m", "ai_scientist", "--repo", str(repo), "pipeline", "all",
                   "--run-id", args.run_id, "--models", *args.models,
                   "--papers-file", str(manifest), "--remote-tokenizer"]
        for key, value in options.items():
            command.extend(["--" + key.replace("_", "-"), str(value)])
        if args.resume:
            command.append("--resume")
        print("Starting the shared full-cycle pipeline.", flush=True)
        code = subprocess.run(command, cwd=repo).returncode
        if code == 130:
            print("Stopped; repeat the same command with --resume to reuse completed work.", flush=True)
        return code
    except PipelineError as error:
        print(f"Operation blocked: {error}", file=sys.stderr)
        return 1
    except ValueError:
        print("Invalid paper-selection metadata; existing files were preserved.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted; frozen selection preserved. A started pipeline can use --run --resume.", file=sys.stderr)
        return 130
    except OSError:
        print("File operation failed; existing files were preserved.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
