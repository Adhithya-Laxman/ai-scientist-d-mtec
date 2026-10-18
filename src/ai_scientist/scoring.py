"""Offline submission snapshots and human-marking integration. No model client."""

import csv
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from . import PipelineError
from .results import FIELDS
from .storage import file_hash, fingerprint, read_json, require_private, write_json
from .submission_pdf import render_submission

MARK_FIELDS = ("submission_id", "rubric_item", "rubric_name", "max_points", "awarded_points",
               "explanation", "human_review_recommended", "human_review_reason")
BENCHMARK_FIELDS = ("submission_id", "document_id", "run_id", "job_id", "model_key", "model_id",
                    "strategy", "solver_status", "marking_source", "rubric_item", "rubric_name",
                    "max_points", "awarded_points", "explanation", "human_review_recommended", "human_review_reason")

# Run the toolkit's existing validator in a fresh process; its compiler uses globals.
_VALIDATOR = r'''
import json, sys, socket
def offline(*args, **kwargs):
    raise RuntimeError("Network disabled in marking validator")
socket.socket = offline
sys.path.insert(0, sys.argv[1])
import exam_common as common
try:
    config = common.load_config(__import__("pathlib").Path(sys.argv[2]))
    data = json.load(sys.stdin)
    if data is None:
        result = {"items": [item.policy_record() for item in config.items],
                  "config_sha256": config.config_sha256, "manifest_sha256": config.manifest_sha256}
    else:
        result = {stem: common.validate_result(value, config, ordered=False) for stem, value in data.items()}
    print(json.dumps(result, allow_nan=False))
except Exception as error:
    print(type(error).__name__, file=sys.stderr)
    sys.exit(1)
'''


def _toolkit(toolkit, config, data=None):
    toolkit = Path(toolkit).absolute()
    for name in ("exam_common.py", "compile_ai_grades.py"):
        path = toolkit / name
        if not path.is_file() or path.is_symlink():
            raise PipelineError("Select the source checkout of the exam-scoring toolkit.")
    result = subprocess.run([sys.executable, "-c", _VALIDATOR, str(toolkit), str(config)],
                            input=json.dumps(data), capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise PipelineError("The local toolkit rejected the marking configuration or criterion scores; inspect them locally.")
    return json.loads(result.stdout)


def _workspace(repo, workspace):
    workspace = Path(workspace).absolute()
    path = workspace / "submission_map.json"
    require_private(repo, [path])
    mapping = read_json(path)
    digest = mapping.pop("fingerprint")
    if fingerprint(mapping) != digest or mapping.get("schema_version") != 1:
        raise PipelineError("Submission mapping changed; create a fresh export batch.")
    batch_path = workspace.parent / "batch.json"
    require_private(repo, [batch_path])
    batch = read_json(batch_path)
    batch_digest = batch.pop("fingerprint")
    if (fingerprint(batch) != batch_digest or mapping["document_id"] != workspace.name
            or workspace.name not in batch["papers"]):
        raise PipelineError("Export batch changed; create a fresh batch.")
    for name, expected_hash in batch["run_config_hashes"].items():
        if Path(name).name != name or not name.endswith(".config.json"):
            raise PipelineError("Invalid exported run configuration path.")
        artifact = workspace.parent / "Runs" / name
        require_private(repo, [artifact])
        if file_hash(artifact) != expected_hash:
            raise PipelineError("Exported run settings changed; create a fresh batch.")
    for submission in mapping["submissions"]:
        stem = submission["submission_id"]
        if not re.fullmatch(r"Exam[0-9]{6,}", stem):
            raise PipelineError("Invalid submission identifier.")
        expected = {f"{folder}/{stem}{suffix}" for folder, suffix in
                    (("Answers", ".md"), ("RawExams", ".pdf"), ("Records", ".json"))}
        if set(submission["artifacts"]) != expected:
            raise PipelineError("Invalid submission artifacts.")
        for name, expected_hash in submission["artifacts"].items():
            artifact = workspace / name
            require_private(repo, [artifact])
            if file_hash(artifact) != expected_hash:
                raise PipelineError("Exported submission changed; create a fresh export batch.")
    mapping["fingerprint"] = digest
    return workspace, mapping


def load_marking_specification(repo, toolkit, config):
    """Validate a private human specification without opening rubric PDFs or using a model."""
    config = Path(config).absolute()
    require_private(repo, [config])
    raw = read_json(config)
    manifest = config.parent / raw["paths"]["manifest"]
    require_private(repo, [manifest])
    return config, _toolkit(toolkit, config)


def _marking_identity(mapping, specification, toolkit):
    return {"schema_version": 1, "mapping_fingerprint": mapping["fingerprint"],
            "config_sha256": specification["config_sha256"], "manifest_sha256": specification["manifest_sha256"],
            "toolkit_code": {name: file_hash(Path(toolkit) / name)
                             for name in ("exam_common.py", "compile_ai_grades.py")}}


def _csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value)
                             for key, value in row.items()})


def marking_template(repo, workspace, config, toolkit, output):
    workspace, mapping = _workspace(repo, workspace)
    config, specification = load_marking_specification(repo, toolkit, config)
    output = Path(output).absolute()
    metadata_path = output.with_suffix(output.suffix + ".metadata.json")
    require_private(repo, [output, metadata_path])
    if output.exists() or metadata_path.exists():
        raise PipelineError("Marking template already exists; select a new output path.")
    if not mapping["submissions"]:
        raise PipelineError("This paper has no nonempty answer submissions to mark.")
    rows = []
    for submission in mapping["submissions"]:
        for item in specification["items"]:
            rows.append(dict(submission_id=submission["submission_id"], rubric_item=item["rubric_item"],
                             rubric_name=item["rubric_name"], max_points=item["max_points"], awarded_points="",
                             explanation="", human_review_recommended="false", human_review_reason=""))
    output.parent.mkdir(parents=True, exist_ok=True)
    _csv(output, MARK_FIELDS, rows)
    write_json(metadata_path, _marking_identity(mapping, specification, toolkit))
    return output


def compile_marks(repo, workspace, config, toolkit, marks, output_dir, *, reviewed=False, require_complete=False):
    workspace, mapping = _workspace(repo, workspace)
    config, specification = load_marking_specification(repo, toolkit, config)
    marks, output_dir = Path(marks).absolute(), Path(output_dir).absolute()
    sidecar = marks.with_suffix(marks.suffix + ".metadata.json")
    require_private(repo, [marks, sidecar, output_dir / "benchmark_scores.csv"])
    if output_dir.exists():
        raise PipelineError("Marking output already exists; choose a new directory.")
    expected = _marking_identity(mapping, specification, toolkit)
    if read_json(sidecar) != expected:
        raise PipelineError("Marking template belongs to a different submission batch or marking specification.")
    if any(not item["conversion"]["ready"] for item in mapping["submissions"]) and not reviewed:
        raise PipelineError("Flagged conversions require local review and --reviewed-conversions.")
    source_hash = file_hash(marks)
    submissions = {item["submission_id"]: item for item in mapping["submissions"]}
    criterion_names = {item["rubric_item"]: item["rubric_name"] for item in specification["items"]}
    grades = {}
    with marks.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(MARK_FIELDS):
            raise PipelineError("Marking CSV must retain the generated column names and order.")
        for row in reader:
            if set(row) != set(MARK_FIELDS) or any(value is None for value in row.values()):
                raise PipelineError("Malformed marking CSV row.")
            stem = row["submission_id"]
            if stem not in submissions:
                raise PipelineError("Marking CSV contains an unknown submission.")
            name = criterion_names.get(row["rubric_item"])
            if row["rubric_name"].startswith("'") and row["rubric_name"][1:] == name:
                row["rubric_name"] = name
            if row["human_review_recommended"].lower() not in {"true", "false"}:
                raise PipelineError("Human review flag must be true or false.")
            review = row["human_review_recommended"].lower() == "true"
            result = grades.setdefault(stem, {"grades": [], "human_review_recommended": review,
                                              "human_review_reason": row["human_review_reason"]})
            if (result["human_review_recommended"], result["human_review_reason"]) != (review, row["human_review_reason"]):
                raise PipelineError("Review flag/reason must agree across a submission's rows.")
            try:
                # Toolkit strict JSON/number validation rejects NaN, infinities and invalid grids.
                maximum = json.loads(row["max_points"])
                awarded = json.loads(row["awarded_points"])
            except ValueError:
                raise PipelineError("Enter every awarded score as a number; missing marks are never zero.") from None
            result["grades"].append({"rubric_item": row["rubric_item"], "rubric_name": row["rubric_name"],
                                     "max_points": maximum, "awarded_points": awarded, "explanation": row["explanation"]})
    if not grades or (require_complete and set(grades) != set(submissions)):
        raise PipelineError("No marks, or submissions are missing from the required complete batch.")
    validated = _toolkit(toolkit, config, grades)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".marks-", dir=output_dir.parent) as temp:
        work = Path(temp)
        for stem, result in validated.items():
            write_json(work / "evals" / (stem + ".json"), result)
        command = [sys.executable, str(Path(toolkit).absolute() / "compile_ai_grades.py"),
                   "--config", str(config), "--evals-dir", str(work / "evals"),
                   "--raw-exams-dir", str(workspace / "RawExams"), "--output-dir", str(work)]
        if require_complete:
            command.append("--require-complete")
        result = subprocess.run(command, capture_output=True, timeout=120)
        if result.returncode:
            raise PipelineError("Local toolkit compilation failed; no output snapshot was published.")
        rows = []
        for stem, result in validated.items():
            identity = submissions[stem]
            for grade in result["grades"]:
                rows.append({"submission_id": stem, "document_id": mapping["document_id"],
                             **{key: identity[key] for key in ("run_id", "job_id", "model_key", "model_id", "strategy", "solver_status")},
                             "marking_source": "human", **grade,
                             "human_review_recommended": result["human_review_recommended"],
                             "human_review_reason": result["human_review_reason"]})
        _csv(work / "benchmark_scores.csv", BENCHMARK_FIELDS, rows)
        coverage = [{"submission_id": stem, "solver_status": identity["solver_status"],
                     "marking_status": "graded" if stem in validated else "ungraded"} for stem, identity in submissions.items()]
        _csv(work / "coverage.csv", ("submission_id", "solver_status", "marking_status"), coverage)
        shutil.copyfile(marks, work / "human_marks.csv")
        write_json(work / "provenance.json", {**expected, "marking_source": "human", "marks_sha256": source_hash,
                   "reviewed_conversions": reviewed})
        _, current = _workspace(repo, workspace)
        if (current["fingerprint"] != mapping["fingerprint"] or file_hash(marks) != source_hash
                or _toolkit(toolkit, config) != specification
                or _marking_identity(mapping, specification, toolkit) != expected):
            raise PipelineError("Inputs changed during compilation; no output snapshot was published.")
        for path in work.rglob("*"):
            if path.is_file():
                require_private(repo, [output_dir / path.relative_to(work)])
        work.rename(output_dir)
    return output_dir


def _identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise PipelineError("Select an identifier using letters, digits, hyphens, or underscores.")
    return value


def export_submissions(repo, run_ids, batch_id):
    repo = Path(repo).resolve()
    target = repo / "results" / "scoring" / _identifier(batch_id)
    require_private(repo, [target / "batch.json"])
    if target.exists():
        raise PipelineError("Batch already exists; choose a new batch ID.")
    target.parent.mkdir(parents=True, exist_ok=True)
    records, locks, configurations = [], [], {}
    try:
        for run_id in sorted(set(run_ids)):
            directory = repo / "results" / _identifier(run_id)
            require_private(repo, [directory / "config.json", directory / ".lock"])
            if not (directory / "config.json").is_file():
                raise PipelineError("Select an existing solver run.")
            lock = (directory / ".lock").open("a+b")
            locks.append(lock)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise PipelineError("A selected run is still running; export after it finishes.") from None
            configurations[run_id] = read_json(directory / "config.json")
            for path in sorted((directory / "jobs").glob("*.json")):
                require_private(repo, [path])
                record = read_json(path)
                if (set(record) != set(FIELDS) or record["job_id"] != path.stem
                        or record["run_id"] != run_id
                        or not re.fullmatch(r"[0-9a-f]{64}", record["document_id"])
                        or not re.fullmatch(r"[0-9a-f]{64}", record["job_id"])):
                    raise PipelineError("Invalid source job record; inspect it locally.")
                records.append(record)
        if not records:
            raise PipelineError("No recorded jobs were found in the selected runs.")
        with tempfile.TemporaryDirectory(prefix=".export-", dir=target.parent) as temp:
            work = Path(temp)
            for run_id, configuration in configurations.items():
                write_json(work / "Runs" / (run_id + ".config.json"), configuration)
            papers = {}
            for record in records:
                papers.setdefault(record["document_id"], []).append(record)
            for document_id, jobs in papers.items():
                workspace = work / document_id
                submissions, excluded = [], []
                for record in sorted(jobs, key=lambda item: (item["run_id"], item["job_id"])):
                    if record["status"] not in {"success", "incomplete"} or not record["answer_markdown"].strip():
                        excluded.append({key: value for key, value in record.items() if key != "answer_markdown"})
                        continue
                    stem = f"Exam{len(submissions) + 1:06d}"
                    paths = [workspace / folder / (stem + suffix) for folder, suffix in
                             (("Answers", ".md"), ("RawExams", ".pdf"), ("Records", ".json"))]
                    markdown, pdf, snapshot = paths
                    markdown.parent.mkdir(parents=True, exist_ok=True)
                    markdown.write_text(record["answer_markdown"], encoding="utf-8")
                    conversion = render_submission(record["answer_markdown"], pdf, stem)
                    write_json(snapshot, record)
                    submissions.append({"submission_id": stem, "run_id": record["run_id"],
                                        "job_id": record["job_id"], "model_key": record["model_key"],
                                        "model_id": record["model_id"], "strategy": record["strategy"],
                                        "solver_status": record["status"], "conversion": conversion,
                                        "artifacts": {str(path.relative_to(workspace)): file_hash(path) for path in paths}})
                mapping = {"schema_version": 1, "document_id": document_id,
                           "submissions": submissions, "excluded_jobs": excluded}
                mapping["fingerprint"] = fingerprint(mapping)
                write_json(workspace / "submission_map.json", mapping)
            batch = {"schema_version": 1, "batch_id": batch_id,
                     "run_ids": sorted(set(run_ids)), "papers": sorted(papers),
                     "run_config_hashes": {path.name: file_hash(path) for path in (work / "Runs").glob("*.json")}}
            batch["fingerprint"] = fingerprint(batch)
            write_json(work / "batch.json", batch)
            for path in work.rglob("*"):
                if path.is_file():
                    require_private(repo, [target / path.relative_to(work)])
            work.rename(target)
        return target
    finally:
        for lock in locks:
            lock.close()
