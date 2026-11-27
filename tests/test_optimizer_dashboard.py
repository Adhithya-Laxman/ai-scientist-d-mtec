"""Read-only dashboard snapshots and loopback HTTP, with invented artifacts."""
from datetime import datetime, timedelta, timezone
import http.client
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from ai_scientist_harness.optimizer_dashboard import RUN_ID, make_server, snapshot


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.now = datetime.now(timezone.utc)
        self.study = self.repo / "results/optimizers" / RUN_ID
        self.pilot = self.repo / "results/optimizer-pilots" / (RUN_ID + "-paper1")
        self.pipeline = self.repo / "results/pipelines" / (RUN_ID + "-paper1")
        self.write(self.study / "command-status.json", {"stage": "pilot", "status": "running", "updated_at": self.now.isoformat()})
        ticks = int(Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(") ", 1)[1].split()[19])
        self.write(self.study / "launch-proof.json", {"pid": os.getpid(), "process_start_ticks": ticks})
        self.write(self.study / "archive.json", {"status": "complete", "candidates": [{}, {}, {}]})
        self.write(self.pilot / "config.json", {"captured_at": (self.now - timedelta(hours=1)).isoformat(),
            "signature": {"models": ["model-a", "model-b", "unavailable"], "skipped": {"unavailable": "disabled"}},
            "plan": {"conditions": ["calc", "calc+web+rag"], "quarantined": []}})
        self.reference = [{"paper": 1, "condition": condition, "model": model, "qid": "Q1", "status": "validated",
            "awarded": awarded, "maximum": 1} for condition in ("none", "tokenizer", "calc", "calc+web+rag")
            for model, awarded in (("model-a", 1), ("model-b", 0), ("unavailable", 1))]
        self.write(self.pilot / "inputs/corrected-baseline.json", self.reference)
        self.write(self.pilot / "inputs/current-reference.json", {"items": self.reference})

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def grade(self, name, model, qid, score, ago=2):
        unit = self.pilot / "units" / name
        self.write(unit / "identity.json", {"model": model, "qid": qid, "answer": "PRIVATE_ANSWER"})
        path = unit / "validated-grade.json"
        self.write(path, {"grades": [{"awarded_points": score, "max_points": 1, "explanation": "PRIVATE_RUBRIC"}]})
        stamp = (self.now - timedelta(seconds=ago)).timestamp()
        os.utime(path, (stamp, stamp))

    def test_live_snapshot_counts_unpublished_grades_and_preserves_matched_losses(self):
        self.pipeline.mkdir(parents=True)
        stamp = (self.now - timedelta(seconds=10)).isoformat()
        line = f"{stamp} | Harness question unit completed | model=model-a unit={'a'*12} status=answered\n"
        (self.pipeline / "progress.log").write_text(line + line + "PRIVATE_QUESTION " + line +
            f"{stamp} | Harness question unit completed | model=model-b unit={'b'*12} status=unanswered\n")
        before = snapshot(self.repo, now=self.now)
        self.assertTrue(before["process_alive"])
        self.assertEqual(before["solver"]["completed"], 2)
        self.assertEqual(before["solver"]["answered"], 1)
        self.assertIsNone(before["comparisons"][0]["score_mean"])
        self.grade("unit-one", "model-a", "Q1", 0)
        after = snapshot(self.repo, now=self.now)
        self.assertEqual((after["grades"]["validated"], after["grades"]["published"]), (1, 0))
        self.assertEqual(after["grades"]["latest_at"], (self.now-timedelta(seconds=2)).isoformat())
        comparison = after["comparisons"][0]
        self.assertEqual((comparison["n"], comparison["matched_cells"], comparison["delta_mean"], comparison["losses"]), (1, 1, -100, 1))
        self.assertEqual(after["baseline_reference"][0]["score_mean"], 50)
        self.assertFalse(after["baseline_reference"][0]["paired"])
        self.assertIsNone(after["grades"]["eta"]["seconds"])
        self.assertNotIn("PRIVATE_", json.dumps(after))

    def test_grading_eta_uses_own_recent_completions_and_does_not_drift_between_polls(self):
        self.pipeline.mkdir(parents=True)
        (self.pipeline / "progress.log").write_text("".join(
            f"{(self.now-timedelta(seconds=60-index)).isoformat()} | Harness question unit completed | "
            f"model=model-a unit={index:012x} status=answered\n" for index in range(6)))
        for index, ago in enumerate((40, 30, 20, 10)):
            self.grade(f"unit-{index}", "model-a", f"Q{index+1}", 0, ago=ago)
        with patch("ai_scientist_harness.optimizer_dashboard._sleep_intervals", return_value=None):
            first = snapshot(self.repo, now=self.now)["grades"]["eta"]
            later = snapshot(self.repo, now=self.now+timedelta(seconds=5))["grades"]["eta"]
            overdue = snapshot(self.repo, now=self.now+timedelta(seconds=25))["grades"]["eta"]
        self.assertEqual((first["calibrated"], first["samples"], first["remaining"]), (True, 3, 2))
        self.assertAlmostEqual(first["seconds"], 10, places=3)
        self.assertEqual(first["finish_at"], later["finish_at"])
        self.assertAlmostEqual(later["seconds"], 5, places=3)
        self.assertIsNone(overdue["seconds"])
        self.assertIn("recalibrating", overdue["label"].lower())

    def test_http_status_is_fresh_private_and_rejects_foreign_host_and_origin(self):
        server = make_server(self.repo, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        self.addCleanup(connection.close)
        connection.request("GET", "/api/status")
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Cache-Control"), "no-store")
        self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
        self.assertEqual(json.loads(response.read())["stage"], "pilot")
        self.write(self.study / "command-status.json", {"stage": "test", "status": "running"})
        connection.request("GET", "/api/status")
        response = connection.getresponse()
        self.assertEqual(json.loads(response.read())["stage"], "test")
        for headers in ({"Host": "example.invalid"}, {"Origin": "https://example.invalid"}):
            connection.request("GET", "/api/status", headers=headers)
            response = connection.getresponse()
            self.assertEqual(response.status, 403)
            response.read()
        connection.request("GET", "/inputs/corrected-baseline.json")
        response = connection.getresponse()
        self.assertEqual(response.status, 404)
        response.read()

    def test_hashed_terminal_partial_is_verified_and_changed_artifacts_are_rejected(self):
        models = [f"model-{index}" for index in range(22)]
        skipped = {f"skip-{index}": "unavailable" for index in range(3)}
        config = {"signature": {"models": models+list(skipped), "skipped": skipped}, "plan": {"conditions": []}}
        self.write(self.pilot / "config.json", config)
        rows = [{"paper": 1, "condition": "optimized", "model": model, "qid": f"Q{number}",
                 "status": "validated" if index*20+number <= 333 else "solver_unanswered", "awarded": 0, "maximum": 1}
                for index, model in enumerate(models) for number in range(1, 21)]
        rows += [{"paper": 1, "condition": "optimized", "model": model, "qid": f"Q{number}",
                  "status": "skipped_unavailable"} for model in skipped for number in range(1, 21)]
        self.write(self.pilot / "grades-private.json", rows)
        self.write(self.pilot / "summary.json", {"status": "partial", "counts": {
            "validated": 333, "solver_unanswered": 107, "skipped_unavailable": 60}})
        (self.pilot / "report.md").write_text("Invented partial report")
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        self.write(self.pilot / "completion.json", {"config_sha256": digest(self.pilot / "config.json"),
            "artifacts": {name: digest(self.pilot / name) for name in ("summary.json", "grades-private.json", "report.md")}})
        self.write(self.study / "command-status.json", {"stage": "complete", "status": "complete"})
        value = snapshot(self.repo, now=self.now)
        self.assertEqual((value["status"], value["integrity"], value["pilot_outcome"]), ("complete", "verified", "partial"))
        self.assertEqual(value["grades"]["eta"]["seconds"], 0)
        summary = json.loads((self.pilot / "summary.json").read_text())
        proof = json.loads((self.pilot / "completion.json").read_text())
        summary["status"] = "complete"
        self.write(self.pilot / "summary.json", summary)
        proof["artifacts"]["summary.json"] = digest(self.pilot / "summary.json")
        self.write(self.pilot / "completion.json", proof)
        self.assertEqual(snapshot(self.repo, now=self.now)["integrity"], "failed")
        summary["status"] = "partial"
        self.write(self.pilot / "summary.json", summary)
        proof["artifacts"]["summary.json"] = digest(self.pilot / "summary.json")
        self.write(self.pilot / "completion.json", proof)
        (self.pilot / "report.md").write_text("Changed report")
        tampered = snapshot(self.repo, now=self.now)
        self.assertEqual(tampered["integrity"], "failed")
        self.assertNotEqual(tampered["status"], "complete")
