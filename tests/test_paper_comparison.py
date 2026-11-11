import unittest
import csv
import json
from pathlib import Path
import tempfile

from ai_scientist.storage import fingerprint
from ai_scientist_harness.paper_comparison import analyze, paired_summary, build, CONDITIONS


class ComparisonTests(unittest.TestCase):
    def test_unavailable_condition_stays_visible_but_does_not_remove_common_models(self):
        conditions = [{"key": "baseline", "kind": "baseline"},
                      {"key": "calc", "kind": "harness"},
                      {"key": "rag", "kind": "harness", "available": False}]
        rows = [{"model_key": "a", "condition": c, "score": s,
                 "grading_status": "graded" if s is not None else "unavailable"}
                for c, s in (("baseline", 40), ("calc", 60), ("rag", None))]
        result, common = analyze(rows, conditions)
        self.assertEqual(common, ["a"])
        self.assertEqual([r["condition"] for r in result["common"]], ["calc"])

    def test_paper3_filters_batch_baseline_and_requires_final_combined_results(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            baseline = "batch-six-001-retry-001"
            combined = "invented-final-combined"
            names = [baseline, combined, "format-recovery-20261105-001-paper3-calc",
                     "format-recovery-20261105-001-paper3-web"]
            for name in names:
                folder = repo / "results/pipelines" / name
                guide = folder / "papers/invented/rubric/grading.json"
                guide.parent.mkdir(parents=True)
                guide.write_text("synthetic guide")
                (folder / "config.json").write_text(json.dumps({"judge": "invented-judge", "from_run": baseline}))
                with (folder / "scores.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["paper_id", "model_key", "max_points", "awarded_points", "score_percent", "grading_status", "solver_status", "visual_information_omitted"])
                    writer.writerow(["invented", "gemma4-31b", 90, 90 if name != baseline else 45,
                                     100 if name != baseline else 50, "graded", "success", "False"])
                    if name == baseline:
                        # Other papers must be filtered before score/scale validation.
                        writer.writerow(["other-paper", "other-model", "private-unused", "", "", "graded", "success", "False"])
                (folder / "format-recovery-summary.json").write_text(json.dumps({"papers": [{"graded": 1, "ungraded": 0, "repaired_units": 2, "missing_units": 1}]}))
            reference = {"status": "unavailable", "retrieved_at": "2026-01-01", "raw": {}}
            (repo / "results/pipelines" / baseline / "artificial_analysis.json").write_text(json.dumps({**reference, "fingerprint": fingerprint(reference)}))
            matrix = repo / "results/matrices/next-five-quota-fixed-20261105-001-paper3"
            matrix.mkdir(parents=True)
            (matrix / "status.json").write_text(json.dumps({"jobs": [{"run_id": combined, "paper_id": "invented", "combination": "calc+web+rag", "effective_combination": "calc+web", "rag_status": "unavailable", "status": "partial"}]}))
            (matrix / "api-phase.json").write_text('{"complete": true}')
            snapshot = {"container_status": "exited", "awake_timing_status": "journal_verified", "elapsed_seconds": 30,
                        "questions_per_paper_assumption": 15, "model_count": 1,
                        "completed_question_units": 15, "answered_question_units": 14, "graded_model_conditions": 1}
            (matrix / "snapshot.json").write_text(json.dumps(snapshot))
            data = build(repo, paper=3)
            self.assertEqual(data["common_models"], ["gemma4-31b"])
            self.assertEqual(data["provenance"]["question_count"], 15)
            self.assertEqual(len(data["records"]), 5)
            self.assertEqual(data["summaries"]["common"][0]["delta_mean"], 50)
            self.assertFalse(data["conditions"][-1]["available"])
            self.assertEqual(data["recovery"][0]["usable_units"], 14)
            snapshot["container_status"] = "running"
            (matrix / "snapshot.json").write_text(json.dumps(snapshot))
            with self.assertRaisesRegex(ValueError, "terminal"):
                build(repo, paper=3)

    def test_missing_scores_are_excluded_and_common_cohort_is_fixed(self):
        conditions = [{"key": "baseline", "kind": "baseline"},
                      {"key": "calc", "kind": "harness"}, {"key": "rag", "kind": "harness"}]
        rows = [{"model_key": m, "condition": c, "score": s,
                 "grading_status": "ungraded" if s is None else "graded"}
                for c, values in {"baseline": {"a": 40, "b": 80},
                                  "calc": {"a": 60, "b": 70}, "rag": {"a": 50, "b": None}}.items()
                for m, s in values.items()]
        result, common = analyze(rows, conditions)
        self.assertEqual(common, ["a"])
        self.assertEqual([r["delta_mean"] for r in result["pairwise"]], [5, 10])
        self.assertEqual([r["delta_mean"] for r in result["common"]], [20, 10])
        self.assertEqual(result["pairwise"][0]["wins"], 1)
        self.assertEqual(result["pairwise"][0]["losses"], 1)
        with self.assertRaises(ValueError):
            analyze(rows + [rows[0]], conditions)

    def test_paired_bootstrap_is_reproducible_and_no_overlap_is_unavailable(self):
        a = {"a": 10, "b": 40, "c": 60}
        b = {k: v + 10 for k, v in a.items()}
        result = paired_summary("calc", a, b, a)
        self.assertEqual((result["ci_low"], result["ci_high"]), (10, 10))
        self.assertEqual(result, paired_summary("calc", a, b, a))
        self.assertIsNone(paired_summary("calc", a, b, [])["delta_mean"])

    def test_build_rejects_changed_frozen_guide_before_comparing_grades(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            for condition in CONDITIONS:
                key = condition["key"]
                name = "qpaper-001" if key == "baseline" else "format-recovery-20261105-001-paper1-" + key.replace("+", "-")
                folder = repo / "results/pipelines" / name
                guide = folder / "papers/invented/rubric/grading.json"
                guide.parent.mkdir(parents=True)
                guide.write_text("invented frozen guide")
                (folder / "config.json").write_text(json.dumps({"judge": "invented-judge", "from_run": "qpaper-001"}))
                fields = ["paper_id", "model_key", "max_points", "awarded_points", "score_percent", "grading_status", "solver_status", "visual_information_omitted"]
                with (folder / "scores.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    writer.writerow(["invented", "gemma4-31b", 90, 90, 100, "graded", "success", "False"])
                (folder / "format-recovery-summary.json").write_text(json.dumps({"papers": [{"graded": 1, "ungraded": 0, "repaired_units": 0, "missing_units": 0}]}))
            reference = {"status": "unavailable", "retrieved_at": "2026-01-01", "raw": {}}
            (repo / "results/pipelines/qpaper-001/artificial_analysis.json").write_text(json.dumps({**reference, "fingerprint": fingerprint(reference)}))
            self.assertEqual(len(build(repo)["common_models"]), 1)
            guide.write_text("changed guide")
            with self.assertRaisesRegex(ValueError, "Frozen grading guide differs"):
                build(repo)


if __name__ == "__main__":
    unittest.main()
