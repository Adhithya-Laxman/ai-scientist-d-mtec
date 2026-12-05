#!/usr/bin/env python3
"""Offline private handoff: package saved artifacts without inference or conversion."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from ai_scientist import PipelineError
from ai_scientist.storage import file_hash, fingerprint, read_json, require_private


def checkpoint(repo, path):
    require_private(repo, [path])
    value = read_json(path)
    recorded = value.pop("fingerprint")
    if fingerprint(value) != recorded:
        raise PipelineError("A frozen checkpoint failed its fingerprint check.")
    return value


def export(repo, runs, output):
    repo, output = repo.resolve(), output.absolute()
    require_private(repo, [output])
    if output.exists():
        raise PipelineError("Output already exists; choose a new ZIP filename.")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run) for run in runs):
        raise PipelineError("Invalid pipeline run ID.")
    started = datetime.now(timezone.utc).isoformat()
    folders = [repo / "results/pipelines" / run for run in runs]
    statuses, selected = {}, {}
    for folder in folders:
        status = checkpoint(repo, folder / "status.json")
        for paper in status["papers"]:
            paper_id = paper["paper_id"]
            if not re.fullmatch(r"[a-f0-9]{24}", paper_id):
                raise PipelineError("Invalid paper ID in pipeline status.")
            statuses[paper_id] = {"pipeline_run_id": folder.name, **paper}
            prepared = folder / "papers" / paper_id / "preprocessed.json"
            if prepared.is_file():
                selected[paper_id] = folder
    output.parent.mkdir(parents=True, exist_ok=True)
    hashes, copied_runs, response_rows, score_rows, papers = {}, set(), [], [], []
    text_paths=[]
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".partial", delete=False) as work:
            temporary = Path(work.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            def put(name, data):
                if name in hashes:
                    raise PipelineError("Duplicate generated archive entry.")
                archive.writestr(name, data)
                hashes[name] = hashlib.sha256(data).hexdigest()

            def add(path, *, name=None, expected=None):
                name = name or "private_snapshot/" + path.relative_to(repo).as_posix()
                if name in hashes:
                    if expected and hashes[name] != expected:
                        raise PipelineError("Conflicting frozen artifact hashes.")
                    return
                require_private(repo, [path])
                if path.suffix=='.json' and b'"_local_request_text"' in path.read_bytes():text_paths.append(path)
                digest = hashlib.sha256()
                entry = name
                if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".xlsx", ".docx"}:
                    entry = zipfile.ZipInfo(name)
                    entry.compress_type = zipfile.ZIP_STORED
                with path.open("rb") as source, archive.open(entry, "w", force_zip64=True) as target:
                    # Capture an append-only log prefix, even if a live run appends later.
                    remaining = os.fstat(source.fileno()).st_size
                    while remaining:
                        block = source.read(min(1024 * 1024, remaining))
                        if not block:
                            raise PipelineError("An artifact changed while being packaged.")
                        target.write(block)
                        digest.update(block)
                        remaining -= len(block)
                if expected and digest.hexdigest() != expected:
                    raise PipelineError("An artifact no longer matches its frozen checkpoint.")
                hashes[name] = digest.hexdigest()

            def pointers(value):
                if isinstance(value, dict):
                    if {"run_id", "records", "states"} <= value.keys():
                        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value["run_id"]):
                            raise PipelineError("Invalid linked model run ID.")
                        for directory, field in (("jobs", "records"), ("states", "states")):
                            for filename, digest in value[field].items():
                                if not re.fullmatch(r"[a-f0-9]{64}\.json", filename):
                                    raise PipelineError("Invalid job checkpoint filename.")
                                target = repo / "results" / value["run_id"] / directory / filename
                                add(target, expected=digest)
                        model_run(value["run_id"])
                    for child in value.values():
                        pointers(child)
                elif isinstance(value, list):
                    for child in value:
                        pointers(child)

            def model_run(run):
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run):
                    raise PipelineError("Invalid linked model run ID.")
                if run in copied_runs:
                    return
                copied_runs.add(run)
                directory = repo / "results" / run
                for pattern in ("config.json", "responses.csv", "journal.jsonl", "jobs/*.json", "states/*.json",
                                "attempts/*/*.metadata.json", "attempts/*/*.response.json"):
                    for path in sorted(directory.glob(pattern)):
                        add(path)
                        if path.name == "config.json" or path.parent.name == "states":
                            pointers(read_json(path))

            for folder in folders:
                config_path = folder / "config.json"
                require_private(repo, [config_path])
                config = read_json(config_path)
                for relative, digest in config["sources"].items():
                    path = Path(relative)
                    if path.is_absolute() or ".." in path.parts or not path.is_relative_to("data/organized"):
                        raise PipelineError("Invalid source path in pipeline metadata.")
                    add(repo / path, expected=digest)
                for name in ("config.json", "status.json", "progress.log", "scores.csv", "report.md", "report.html", "artificial_analysis.json"):
                    path = folder / name
                    if path.is_file():
                        add(path)
                for pointer in sorted((folder / "calls").glob("*.json")):
                    add(pointer)
                    model_run(read_json(pointer)["run_id"])
                for paper_dir in sorted((folder / "papers").glob("*")):
                    if not paper_dir.is_dir() or not re.fullmatch(r"[a-f0-9]{24}", paper_dir.name):
                        continue
                    for pattern in ("*.json", "*.csv", "rubric/*.json", "grades/*.json", "compiled/**/*"):
                        for path in sorted(paper_dir.glob(pattern)):
                            if not path.is_file() or path.suffix not in {".json", ".csv", ".xlsx", ".pdf"}:
                                continue
                            add(path)
                            if path.name == "baseline.json":
                                pointers(checkpoint(repo, path))

            for paper_id, status in sorted(statuses.items()):
                item = {"paper_id": paper_id, "latest_observed_status": status, "ready": paper_id in selected}
                if paper_id not in selected:
                    papers.append(item)
                    continue
                folder = selected[paper_id]
                paper_dir = folder / "papers" / paper_id
                prepared = checkpoint(repo, paper_dir / "preprocessed.json")
                for name, digest in prepared["grading_artifacts"].items():
                    if name not in {"grading.json", "exam_config.json", "rubric_manifest.json"}:
                        raise PipelineError("Invalid frozen rubric artifact.")
                    add(paper_dir / "rubric" / name, expected=digest)
                add(paper_dir / "rubric/grading.json", expected=prepared["guide_sha256"])
                guide = read_json(paper_dir / "rubric/grading.json")
                prefix = f"solver_inputs/{paper_id}"
                put(prefix + "/question.md", prepared["texts"]["questions"].encode())
                inventory = [{key: question[key] for key in ("id", "type", "visual_dependency")}
                             for question in guide["questions"]]
                put(prefix + "/questions.json", json.dumps({"questions": inventory}, indent=2).encode())
                page_images = []
                for role, record in prepared["documents"].items():
                    relative = Path(record["source"])
                    if role not in {"questions", "solutions", "rubrics"} or relative.is_absolute() or ".." in relative.parts or not relative.is_relative_to("data/organized"):
                        raise PipelineError("Invalid prepared source role/path.")
                    source = repo / relative
                    require_private(repo, [source])
                    # The source hash is already captured while copying its original bytes.
                    source_hash = hashes["private_snapshot/" + relative.as_posix()]
                    cached = repo / "data/pipeline/prepared" / fingerprint({"source": source_hash, "role": role, "version": 1})
                    metadata = checkpoint(repo, cached / "metadata.json")
                    if fingerprint(metadata) != record["fingerprint"]:
                        raise PipelineError("Prepared document fingerprint changed.")
                    add(cached / "metadata.json")
                    for name, digest in metadata["artifacts"].items():
                        if Path(name).name != name or name.startswith("."):
                            raise PipelineError("Invalid prepared artifact path.")
                        add(cached / name, expected=digest)
                    if role == "questions":
                        add(source, name=prefix + "/question_source" + source.suffix, expected=source_hash)
                        for page in metadata["pages"]:
                            name = page["image"]
                            if name is not None:
                                add(cached / name, name=prefix + "/images/" + name, expected=metadata["artifacts"][name])
                            page_images.append(name)
                texts = prepared["page_texts"]["questions"]
                if len(texts) != len(page_images):
                    raise PipelineError("Prepared text/image page counts differ.")
                put(prefix + "/pages.json", json.dumps({"pages": [
                    {"number": i, "markdown": text, "image": "images/" + image if image else None}
                    for i, (text, image) in enumerate(zip(texts, page_images), 1)]}, indent=2).encode())
                item.update(source_pipeline_run_id=folder.name, course=prepared["course"],
                            question_source=prepared["documents"]["questions"]["source"],
                            solver_input_directory=prefix, rubric_sha256=prepared["guide_sha256"],
                            rubric_source=prepared["rubric_source"],
                            preprocessed_checkpoint="private_snapshot/" + (paper_dir / "preprocessed.json").relative_to(repo).as_posix(),
                            baseline_available=(paper_dir / "baseline.json").is_file(),
                            grading_checkpoint_available=(paper_dir / "graded.json").is_file())
                if item["baseline_available"]:
                    baseline = checkpoint(repo, paper_dir / "baseline.json")
                    pointers(baseline)
                    item["baseline_run_id"] = baseline["run_id"]
                    records = []
                    for filename in baseline["records"]:
                        record = read_json(repo / "results" / baseline["run_id"] / "jobs" / filename)
                        records.append(record)
                        response_rows.append({"paper_id": paper_id, "source_pipeline_run_id": folder.name,
                                              "rubric_sha256": prepared["guide_sha256"], **record})
                    item["baseline_status_counts"] = {status: sum(r["status"] == status for r in records)
                                                      for status in sorted({r["status"] for r in records})}
                if item["grading_checkpoint_available"]:
                    graded = checkpoint(repo, paper_dir / "graded.json")
                    score_rows.extend({**row, "source_pipeline_run_id": folder.name,
                                       "rubric_sha256": prepared["guide_sha256"]} for row in graded["scores"])
                papers.append(item)
            for filename, rows, fallback_fields in (("responses.csv", response_rows, ("paper_id", "job_id", "status")),
                                                     ("scores.csv", score_rows, ("paper_id", "model_key", "grading_status", "score_percent"))):
                buffer = io.StringIO(newline="")
                columns = list(dict.fromkeys(key for row in rows for key in row)) or list(fallback_fields)
                writer = csv.DictWriter(buffer, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
                put("baseline_results/" + filename, buffer.getvalue().encode())
            from ai_scientist.request_text_store import snapshot
            saved=snapshot(repo,output.parent/'request-text-snapshots',paths=text_paths)
            if saved is not None:
                add(saved,name='private_snapshot/results/request-text/objects.sqlite3')
            readme = repo / "docs/HARNESS_BENCHMARKING.md"
            put("README_HARNESS_BENCHMARKING.md", readme.read_bytes())
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True)
            summary = {"papers": len(papers), "ready": len(selected), "blocked": len(papers) - len(selected),
                       "baseline_job_records": len(response_rows), "score_rows": len(score_rows), "linked_model_runs": len(copied_runs)}
            manifest = {"schema_version": 1, "snapshot_started_at_utc": started,
                        "snapshot_finished_at_utc": datetime.now(timezone.utc).isoformat(),
                        "pipeline_runs_oldest_to_newest": runs, "summary": summary, "papers": papers,
                        "source_revision": revision.stdout.strip() if revision.returncode == 0 else None,
                        "exporter_sha256": file_hash(Path(__file__)),
                        "source_checkout_dirty": bool(dirty.stdout.strip()),
                        "snapshot_is_atomic_across_live_runs": False}
            put("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False).encode())
            archive.writestr("SHA256SUMS", "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())))
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise PipelineError("ZIP integrity verification failed.")
        os.link(temporary, output)
        return summary
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--runs", nargs="+", required=True, help="pipeline runs ordered oldest to newest; last successful preprocessing wins")
    parser.add_argument("--output", type=Path, required=True, help="new gitignored ZIP path inside the repository")
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        output = args.output if args.output.is_absolute() else repo / args.output
        summary = export(repo, args.runs, output)
        print(json.dumps({"archive": str(output), **summary}))
        return 0
    except PipelineError as error:
        print(f"Export blocked: {error}")
        return 1
    except (OSError, ValueError, KeyError, TypeError):
        print("Export blocked: inspect source/checkpoint integrity, private paths and free disk space locally. No archive was published.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
