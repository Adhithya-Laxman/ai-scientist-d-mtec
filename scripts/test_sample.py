#!/usr/bin/env python3
"""Run a real full-cycle smoke test on the toolkit's invented example only.

No original dataset inventory is scanned. Questions are generated from the public
demo source because RawExams/Exam001.pdf already contains a completed answer.
"""

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from ai_scientist import PipelineError
from ai_scientist.cli import main as pipeline_main
from ai_scientist.storage import file_hash, read_json, require_private, write_json
from ai_scientist.submission_pdf import render_submission


def create_sample(repo, toolkit, *, provided=True):
    repo, toolkit = Path(repo).resolve(), Path(toolkit).resolve()
    code = toolkit / "tools/build_demo_materials.py"
    marker = toolkit / "examples/minimal_exam/SYNTHETIC.md"
    if not code.is_file() or not marker.is_file() or "invented demonstration" not in marker.read_text():
        raise PipelineError("This helper requires the source toolkit's explicitly synthetic example.")
    sources = {"code": code, "solutions": toolkit / "examples/minimal_exam/RawExams/Exam001.pdf",
               "rubrics": toolkit / "examples/minimal_exam/Rubrics/rubric.pdf"}
    paths = {role: repo / "data/organized" / role / "__synthetic_toolkit_demo__" / (role + ".pdf")
             for role in ("questions", "solutions", "rubrics")}
    manifest = repo / "data/pipeline/samples" / ("provided.json" if provided else "generated.json")
    evidence = repo / "data/pipeline/samples/toolkit-demo.json"
    require_private(repo, [*paths.values(), manifest, evidence])
    hashes = {key: file_hash(path) for key, path in sources.items()}
    if evidence.exists():
        old = read_json(evidence)
        if old["sources"] != hashes or old["artifacts"] != {role: file_hash(path) for role, path in paths.items()}:
            raise PipelineError("Synthetic demo source or generated artifacts changed; preserve the existing test run.")
    else:
        if any(path.exists() for path in paths.values()):
            raise PipelineError("Synthetic sample paths already exist without provenance; originals were preserved.")
        tree = ast.parse(code.read_text())
        assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "questions" for target in node.targets))
        questions = ast.literal_eval(assignment.value)
        if not isinstance(questions, list) or not questions:
            raise PipelineError("The demo source no longer defines literal synthetic questions.")
        markdown = "# Synthetic question paper\n\n" + "\n\n".join(text for _, text in questions)
        conversion = render_submission(markdown, paths["questions"], "SYNTHETIC-QUESTIONS")
        if not conversion["ready"]:
            raise PipelineError("The synthetic question conversion failed automatic fidelity checks.")
        for role in ("solutions", "rubrics"):
            paths[role].parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sources[role], paths[role])
        write_json(evidence, {"sources": hashes, "artifacts": {role: file_hash(path) for role, path in paths.items()},
                              "synthetic_only": True, "question_conversion": conversion})
    write_json(manifest, [{role: str(path.relative_to(repo)) for role, path in paths.items() if provided or role != "rubrics"}])
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="sample-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--without-provided-rubric", action="store_true")
    parser.add_argument("--toolkit", type=Path, default=Path("../command_line_scoring"))
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    toolkit = args.toolkit.resolve()
    manifest = create_sample(repo, toolkit, provided=not args.without_provided_rubric)
    command = ["--repo", str(repo), "pipeline", "all", "--run-id", args.run_id,
               "--models", *args.models, "--papers-file", str(manifest), "--toolkit", str(toolkit), "--remote-tokenizer"]
    if args.resume:
        command.append("--resume")
    return pipeline_main(command)


if __name__ == "__main__":
    raise SystemExit(main())
