"""Read-only numeric status for the separately running optimization study."""
from collections import Counter, defaultdict
import argparse
from datetime import datetime, timedelta, timezone
import json
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
from pathlib import Path
import re
from statistics import mean, median

from .monitor import _sleep_intervals

RUN_ID = "hybrid-search-20261121-001"
ELIGIBLE, SKIPPED = 440, 60
CONDITIONS = {"none", "tokenizer", "calc", "web", "rag", "calc+web", "calc+rag", "web+rag", "calc+web+rag"}
COMPLETION = re.compile(r"(?P<at>\S+) \| Harness question unit completed \| model=(?P<model>[\w.-]+) "
                        r"unit=(?P<unit>[0-9a-f]{12}) status=(?P<status>answered|unanswered)")


def _safe(repo, path):
    return path.resolve().is_relative_to(repo) and not any(
        part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(repo))


def _load(repo, path, default):
    try:
        if not _safe(repo, path):
            return default
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, type(default)) else default
    except (OSError, ValueError, UnicodeError):
        return default


def _time(value):
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _alive(proof):
    pid, expected = proof.get("pid"), proof.get("process_start_ticks")
    if type(pid) is not int or pid <= 0 or type(expected) is not int:
        return False
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return fields[0] not in {"Z", "X", "x"} and int(fields[19]) == expected
    except (OSError, ValueError, IndexError):
        return False


def _empty_eta(label, remaining):
    return dict(seconds=None, low_seconds=None, high_seconds=None, finish_at=None, label=label,
                calibrated=False, samples=0, remaining=remaining, method="unavailable", timing_basis="raw_wall")


def _quantile(values, fraction):
    values = sorted(values)
    position = (len(values)-1) * fraction
    left = int(position)
    right = min(left+1, len(values)-1)
    return values[left] + (values[right]-values[left]) * (position-left)


def _forecast(now, last, remaining, intervals, label, *, pauses=None):
    def paused(start, end):
        return sum(max(0, min(end, right)-max(start, left)) for left, right in pauses or [])
    elapsed = (now-last).total_seconds()-paused(last.timestamp(), now.timestamp())
    seconds = remaining*mean(intervals)-elapsed
    if seconds <= 0 and remaining:
        eta = _empty_eta("Slower than recent pace; recalibrating", remaining)
        eta["stale"] = True
        return eta
    return dict(seconds=max(0, seconds), low_seconds=min(max(0, seconds), max(0, remaining*_quantile(intervals, .25)-elapsed)),
        high_seconds=max(0, seconds, remaining*_quantile(intervals, .75)-elapsed),
        finish_at=(now+timedelta(seconds=max(0, seconds))).isoformat(), label=label,
        calibrated=True, samples=len(intervals), remaining=remaining, method="own recent completion intervals",
        mean_interval=mean(intervals), median_interval=median(intervals), timing_basis="awake" if pauses is not None else "raw_wall",
        paused_seconds_known=sum(right-left for left, right in pauses) if pauses is not None else None, stale=False)


def _grade_eta(times, remaining, now, terminal_at=None):
    if len(times) < 4:
        return _empty_eta("Calibrating grading rate", remaining)
    times = sorted(times)[-21:]
    pauses = _sleep_intervals(times[0], now.timestamp())
    intervals = [right-left-sum(max(0, min(right, end)-max(left, start)) for start, end in pauses or [])
                 for left, right in zip(times, times[1:])]
    if any(interval <= 0 for interval in intervals):
        return _empty_eta("Invalid completion timestamps; recalibrating", remaining)
    anchor = max(times[-1], terminal_at or times[-1])
    eta = _forecast(now, datetime.fromtimestamp(anchor, timezone.utc), remaining, intervals,
        "Early estimate at recent grading pace" if len(intervals) < 20 else "At observed grading pace", pauses=pauses)
    eta.update(window_start=datetime.fromtimestamp(times[0], timezone.utc).isoformat(),
               window_end=datetime.fromtimestamp(times[-1], timezone.utc).isoformat())
    return eta


def _solver_eta(solver, now):
    remaining = max(0, ELIGIBLE-solver["completed"])
    if not remaining:
        eta = _empty_eta("Solving complete", 0)
        eta.update(seconds=0, low_seconds=0, high_seconds=0, finish_at=now.isoformat())
        return eta
    points = solver["points"][-50:]
    if len(points) < 4:
        return _empty_eta("Calibrating solving rate", remaining)
    intervals = []
    previous = points[0]
    for point in points[1:]:
        elapsed = (_time(point["at"])-_time(previous["at"])).total_seconds()
        completed = point["completed"]-previous["completed"]
        if elapsed > 0 and completed > 0:
            intervals.append(elapsed/completed)
            previous = point
    if len(intervals) < 3:
        return _empty_eta("Calibrating solving rate", remaining)
    label = "At recent solving pace" if remaining > 22 else "At recent pace; final tasks may take longer"
    return _forecast(now, _time(points[-1]["at"]), remaining, intervals, label)


def _progress(repo, path, models, now):
    events = []
    try:
        for line in (path.read_text().splitlines() if _safe(repo, path) else []):
            hit = COMPLETION.fullmatch(line)
            if not hit or hit["model"] not in models:
                continue
            stamp = _time(hit["at"])
            if stamp and stamp <= now:
                events.append((stamp, hit["model"], hit["unit"], hit["status"]))
    except (OSError, UnicodeError):
        pass
    seen, counts, points = {}, Counter(), []
    for stamp, model, unit, status in sorted(events):
        key = model, unit
        previous = seen.get(key)
        if previous == status:
            continue
        if previous:
            counts[previous] -= 1
        seen[key] = status
        counts[status] += 1
        points.append(dict(at=stamp.isoformat(), completed=len(seen), answered=counts["answered"],
                           unanswered=counts["unanswered"]))
    return dict(completed=len(seen), answered=counts["answered"], unanswered=counts["unanswered"], points=points,
                eta=_empty_eta("Calibrating solving rate", max(0, ELIGIBLE-len(seen))))


def _accepted(rows, models, quarantine):
    result = []
    if not isinstance(rows, list):
        return result
    for row in rows:
        if (not isinstance(row, dict) or row.get("paper") != 1 or row.get("model") not in models
                or not isinstance(row.get("qid"), str) or row.get("condition") not in CONDITIONS | {"optimized"}
                or row.get("status") != "validated" or row.get("policy_zero") or (1, row["qid"]) in quarantine):
            continue
        awarded, maximum = row.get("awarded"), row.get("maximum")
        if _number(awarded) and _number(maximum) and maximum > 0 and 0 <= awarded <= maximum:
            result.append({key: row[key] for key in ("paper", "model", "qid", "condition", "status", "awarded", "maximum")})
    return result


def _baseline(rows, condition, label):
    grouped = defaultdict(list)
    for row in rows:
        if row["condition"] == condition:
            grouped[row["model"]].append(100 * row["awarded"] / row["maximum"])
    return dict(id=condition, label=label, score_mean=mean(mean(values) for values in grouped.values()) if grouped else None,
                models=len(grouped), cells=sum(map(len, grouped.values())), paired=False)


def _file_hash(repo, path):
    if not _safe(repo, path):
        return None
    try:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _completion(repo, pilot, config, rows):
    path = pilot / "completion.json"
    if not path.exists():
        return "pending", None
    proof = _load(repo, path, {})
    artifacts = proof.get("artifacts", {})
    if (proof.get("config_sha256") != _file_hash(repo, pilot / "config.json") or not isinstance(artifacts, dict)
            or not {"summary.json", "grades-private.json", "report.md"} <= set(artifacts)):
        return "failed", None
    for name, expected in artifacts.items():
        if (not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts
                or not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected)
                or _file_hash(repo, pilot / name) != expected):
            return "failed", None
    summary = _load(repo, pilot / "summary.json", {})
    if summary.get("status") not in {"complete", "partial"}:
        return "failed", None
    signature = config.get("signature", {})
    models, skipped = set(signature.get("models", [])), set(signature.get("skipped", {}))
    counts, cells, per_model = Counter(), set(), Counter()
    for row in rows:
        if (not isinstance(row, dict) or row.get("model") not in models or not isinstance(row.get("qid"), str)
                or row.get("paper") != 1 or row.get("condition") != "optimized"):
            return "failed", None
        status, key = row.get("status"), (row["model"], row["qid"])
        if (key in cells or status not in {"validated", "failed", "solver_unanswered", "skipped_unavailable"}
                or (status == "skipped_unavailable") != (row["model"] in skipped)):
            return "failed", None
        if status == "validated" and not _accepted([row], models, set()):
            return "failed", None
        cells.add(key)
        counts[status] += 1
        per_model[row["model"]] += 1
    declared = summary.get("counts", {})
    if (not isinstance(declared, dict) or any(type(count) is not int or count < 0 for count in declared.values())
            or Counter(declared) != counts or len(cells) != ELIGIBLE+SKIPPED
            or counts["skipped_unavailable"] != SKIPPED or len(models-skipped) != 22 or len(skipped) != 3
            or any(per_model[model] != 20 for model in models)
            or (summary["status"] == "complete") != (counts["failed"]+counts["solver_unanswered"] == 0)):
        return "failed", None
    return "verified", summary["status"]


def snapshot(repo, now=None):
    """Read current artifacts; expose counts and paired numeric grades only."""
    repo = Path(repo).resolve()
    now = _time((now or datetime.now(timezone.utc)).isoformat())
    study = repo / "results/optimizers" / RUN_ID
    pilot = repo / "results/optimizer-pilots" / (RUN_ID + "-paper1")
    pipeline = repo / "results/pipelines" / (RUN_ID + "-paper1")
    command = _load(repo, study / "command-status.json", {})
    config = _load(repo, pilot / "config.json", {})
    signature, plan = config.get("signature", {}), config.get("plan", {})
    models = set(signature.get("models", [])) - set(signature.get("skipped", {}))
    quarantine = {(row.get("paper"), row.get("qid")) for row in plan.get("quarantined", []) if isinstance(row, dict)}
    raw_rows = _load(repo, pilot / "grades-private.json", [])
    published = [row for row in raw_rows if isinstance(row, dict) and row.get("paper") == 1
                 and row.get("model") in models and isinstance(row.get("qid"), str) and row.get("condition") == "optimized"]
    cells = {(row["model"], row["qid"]): row for row in published}
    published_counts = Counter(row.get("status") for row in cells.values())
    grade_times = {}
    captured = _time(config.get("captured_at"))
    for path in sorted((pilot / "units").glob("*/validated-grade.json")):
        identity = _load(repo, path.with_name("identity.json"), {})
        grade = _load(repo, path, {}).get("grades", [])
        if (identity.get("model") not in models or not isinstance(identity.get("qid"), str)
                or not isinstance(grade, list) or not grade):
            continue
        if any(not isinstance(row, dict) or not _number(row.get("awarded_points")) or not _number(row.get("max_points"))
               or not 0 <= row["awarded_points"] <= row["max_points"] for row in grade):
            continue
        maximum = sum(row["max_points"] for row in grade)
        if maximum <= 0:
            continue
        row = dict(paper=1, model=identity["model"], qid=identity["qid"], condition="optimized", status="validated",
                   awarded=sum(row["awarded_points"] for row in grade), maximum=maximum)
        cells[(row["model"], row["qid"])] = row
        try:
            stamp = path.stat().st_mtime
            if captured and captured.timestamp() <= stamp <= now.timestamp():
                grade_times[(row["model"], row["qid"])] = stamp
        except OSError:
            pass
    counts = Counter(row.get("status") for row in cells.values())
    counts["validated"] = len(_accepted(list(cells.values()), models, set()))
    solver = _progress(repo, pipeline / "progress.log", models, now)
    solver["eta"] = _solver_eta(solver, now)
    remaining = max(0, solver["answered"]-counts["validated"]-counts["failed"])
    terminal_at = None
    published_path = pilot / "grades-private.json"
    if counts["failed"] and _safe(repo, published_path):
        try:
            stamp = published_path.stat().st_mtime
            if captured and captured.timestamp() <= stamp <= now.timestamp():
                terminal_at = stamp
        except OSError:
            pass
    eta = _grade_eta(list(grade_times.values()), remaining, now, terminal_at)
    if not remaining and solver["completed"] >= ELIGIBLE:
        eta = _empty_eta("Grading finished; finalizing", 0)
        eta.update(seconds=0, low_seconds=0, high_seconds=0, finish_at=now.isoformat())
    before = _accepted(_load(repo, pilot / "inputs/corrected-baseline.json", []), models, quarantine)
    current = _accepted(_load(repo, pilot / "inputs/current-reference.json", {}).get("items", []), models, quarantine)
    after = _accepted(list(cells.values()), models, quarantine)
    from .optimizer_pilot import _comparisons
    conditions = [condition for condition in plan.get("conditions", []) if condition in CONDITIONS]
    comparisons = _comparisons(before, current, after, models, conditions, quarantine)
    fields = ("reference", "n", "matched_cells", "baseline_mean", "score_mean", "delta_mean", "wins", "losses", "ties", "ci_low", "ci_high")
    archive = _load(repo, study / "archive.json", {})
    status = command.get("status") if command.get("status") in {"running", "complete", "failed"} else "unknown"
    integrity, outcome = _completion(repo, pilot, config, raw_rows) if status == "complete" else ("pending", None)
    if status == "complete" and integrity != "verified":
        status = "failed" if integrity == "failed" else "unknown"
    if integrity == "verified":
        eta = _empty_eta("Finished" if outcome == "complete" else "Finished with coverage gaps", 0)
        eta.update(seconds=0, low_seconds=0, high_seconds=0, finish_at=now.isoformat())
    return dict(now=now.isoformat(), run_id=RUN_ID,
        stage=command.get("stage") if command.get("stage") in {"search", "freeze", "test", "pilot", "complete"} else "unknown",
        status=status, integrity=integrity, pilot_outcome=outcome,
        status_updated_at=command.get("updated_at") if _time(command.get("updated_at")) else None,
        process_alive=_alive(_load(repo, study / "launch-proof.json", {})),
        planned=dict(eligible=ELIGIBLE, skipped=SKIPPED, total=ELIGIBLE+SKIPPED), solver=solver,
        grades=dict(validated=counts["validated"], published=published_counts["validated"],
                    failed=counts["failed"], unanswered=counts["solver_unanswered"], skipped=SKIPPED,
                    latest_at=datetime.fromtimestamp(max(grade_times.values()), timezone.utc).isoformat() if grade_times else None,
                    completed=sum(counts[key] for key in ("validated", "failed", "solver_unanswered")), eta=eta),
        search=dict(candidate_count=len(archive.get("candidates", [])), complete=archive.get("status") == "complete"),
        comparisons=[{key: row[key] for key in fields} for row in comparisons], eta=eta,
        baseline_reference=[_baseline(before, condition, label) for condition, label in
            (("none", "Original corrected baseline"), ("tokenizer", "Aligned no-tools"),
             ("calc", "Previous calculator"), ("calc+web+rag", "Previous calculator + web + RAG"))])


def make_server(repo, port=8767, *, status_reader=None, html=None):
    """Bind the dashboard to loopback; routes expose no filesystem paths."""
    repo = Path(repo).resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body=b"", content_type="text/plain; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            host = self.headers.get("Host", "").lower()
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            origin = self.headers.get("Origin")
            if host not in allowed or (origin is not None and origin != "http://"+host):
                self.send(403)
                return
            if self.path == "/api/status":
                try:
                    body = json.dumps(status_reader() if status_reader else snapshot(repo), allow_nan=False).encode()
                    self.send(200, body, "application/json; charset=utf-8")
                except Exception:
                    self.send(503, b'{"status":"unavailable"}', "application/json; charset=utf-8")
            elif self.path == "/":
                try:
                    self.send(200, (html or Path(__file__).with_name("optimizer_dashboard.html")).read_bytes(), "text/html; charset=utf-8")
                except OSError:
                    self.send(503)
            else:
                self.send(404)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args(argv)
    try:
        with make_server(args.repo, args.port) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except Exception:
        print("Dashboard server unavailable.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
