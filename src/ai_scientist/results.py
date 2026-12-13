"""One local writer; durable per-job records are the source of truth for CSV."""

from ai_scientist import PipelineError
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from .storage import file_hash, fingerprint, read_json, require_private, write_json

FIELDS = (
    "run_id", "job_id", "document_id", "source_path", "model_key", "model_id", "strategy",
    "input_mode", "status", "answer_markdown", "started_at", "elapsed_seconds",
    "prompt_tokens", "completion_tokens", "finish_reason", "attempt_count", "error_category",
)


class RunStore:
    def __init__(self, repo: Path, run_id: str, config: dict, resume=False):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
            raise PipelineError("Run IDs must use letters, numbers, hyphens, or underscores.")
        self.repo, self.run_id = repo, run_id
        self.directory = repo / "results" / run_id
        require_private(repo, [self.directory / name for name in ("config.json", "responses.csv", "journal.jsonl", ".lock")])
        self.records, self.started = {}, {}
        if resume and not self.directory.is_dir():
            raise PipelineError("Resume requires an existing run directory.")
        if not resume:
            if self.directory.exists():
                raise PipelineError("Run already exists; explicitly resume it or choose a new run ID.")
            self.directory.mkdir(parents=True, exist_ok=False)
        # shortcut: POSIX locking; add a Windows backend if this runner is used there.
        self._lock = (self.directory / ".lock").open("a+b")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise PipelineError("This run is already running in another process.") from None
        try:
            if resume:
                if fingerprint(read_json(self.directory / "config.json")) != fingerprint(config):
                    raise PipelineError("Resume requires exactly matching run configuration.")
                self._recover_journal()
                for path in sorted((self.directory / "jobs").glob("*.json")):
                    require_private(repo, [path])
                    record = read_json(path)
                    if not re.fullmatch(r"[0-9a-f]{64}", path.stem) or record.get("job_id") != path.stem or record.get("run_id") != run_id or set(record) not in (set(FIELDS), set(FIELDS) | {'tool_calls'}) or ('tool_calls' in record and (not isinstance(record['tool_calls'], list) or not record['tool_calls'])):
                        raise PipelineError("Invalid result checkpoint; inspect the run locally.")
                    self.records[path.stem] = record
            else:
                write_json(self.directory / "config.json", config)
            self.write_csv()
        except BaseException:
            self.close()
            raise

    def close(self):
        self._lock.close()

    def _recover_journal(self):
        path = self.directory / "journal.jsonl"
        if not path.exists():
            return
        data = path.read_bytes()
        lines, offset = data.splitlines(keepends=True), 0
        for index, line in enumerate(lines):
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                if index != len(lines) - 1:
                    raise PipelineError("Execution journal is corrupt; inspect it locally.") from None
                with path.open("r+b") as stream:
                    stream.truncate(offset)
                    stream.flush()
                    os.fsync(stream.fileno())
                return
            if event.get("event") == "request_started":
                job = event["job_id"]
                self.started[job] = max(self.started.get(job, 0), event["attempt"])
            offset += len(line)
        if data and not data.endswith(b"\n"):
            with path.open("ab") as stream:
                stream.write(b"\n")
                stream.flush()
                os.fsync(stream.fileno())

    def event(self, value):
        with (self.directory / "journal.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if value.get("event") == "request_started":
            self.started[value["job_id"]] = value["attempt"]

    def save_attempt(self, job_id, number, attempt):
        prefix = self.directory / "attempts" / job_id / str(number)
        require_private(self.repo, [prefix.with_suffix(".response.json"), prefix.with_suffix(".metadata.json")])
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if 'wire_response_body' in attempt:
            legacy = prefix.with_suffix('.stream.sse')
            if legacy.exists() or legacy.is_symlink():
                raise FileExistsError('Raw wire evidence already exists for this attempt.')
            wire = prefix.with_suffix('.stream.sse.gz')
            require_private(self.repo, [wire])
            with wire.open('xb') as stream:
                stream.write(gzip.compress(attempt['wire_response_body'], compresslevel=1, mtime=0))
                stream.flush()
                os.fsync(stream.fileno())
            attempt = {**attempt,
                       'wire_response_sha256': hashlib.sha256(attempt['wire_response_body']).hexdigest(),
                       'wire_response_stored_sha256': file_hash(wire),
                       'wire_response_compression': 'gzip'}
        if "body" in attempt:
            with prefix.with_suffix(".response.json").open("xb") as stream:
                stream.write(attempt["body"])
                stream.flush()
                os.fsync(stream.fileno())
        write_json(prefix.with_suffix(".metadata.json"), {key: value for key, value in attempt.items() if key not in {"body", 'wire_response_body'}})

    def save(self, record):
        job_id = record["job_id"]
        require_private(self.repo, [self.directory / "jobs" / f"{job_id}.json"])
        write_json(self.directory / "jobs" / f"{job_id}.json", record)
        self.records[job_id] = record
        self.event({"event": "result", "job_id": job_id, "status": record["status"]})
        self.write_csv()

    def write_csv(self):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=self.directory, prefix=".csv-", delete=False) as stream:
                temporary = Path(stream.name)
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                for key in sorted(self.records):
                    writer.writerow({name: self.records[key][name] for name in FIELDS})
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.directory / "responses.csv")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
