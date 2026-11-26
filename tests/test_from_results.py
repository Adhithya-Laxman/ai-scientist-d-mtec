"""The converter turns a (tiny, invented) matrix run into per-question attempts correctly."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from ai_scientist_eval.from_results import convert_matrix, failure_reason

MATRIX_FIELDS = ["parent", "case_run", "paper_id", "course", "model_key", "grading_status", "error_category",
                 "baseline_grading_status", "score_percent", "baseline_score_percent", "prompt_tokens", "completion_tokens", "elapsed_seconds"]
GRADING = {"fingerprint": "fp1", "questions": [{"id": "Q1"}, {"id": "Q2"}],
           "criteria": [{"rubric_item": "Q1.a", "question_id": "Q1", "max_points": 2},
                        {"rubric_item": "Q1.b", "question_id": "Q1", "max_points": 2},
                        {"rubric_item": "Q2.a", "question_id": "Q2", "max_points": 6}]}


def write_paper(root, run, points):
    paper = root / "pipelines" / run / "papers" / "P"
    (paper / "rubric").mkdir(parents=True)
    (paper / "rubric/grading.json").write_text(json.dumps(GRADING))
    with open(paper / "criteria.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["model_key", "rubric_item", "awarded_points", "explanation"])
        w.writeheader()
        for model, items in points.items():
            for item, value in items.items():
                w.writerow({"model_key": model, "rubric_item": item, "awarded_points": value, "explanation": "not read"})


class Converter(unittest.TestCase):
    def test_per_question_points_failures_and_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_paper(root, "case1", {"m1": {"Q1.a": 2, "Q1.b": 1, "Q2.a": 0}})
            write_paper(root, "base", {"m1": {"Q1.a": 0, "Q1.b": 0, "Q2.a": 6}, "m2": {"Q1.a": 2, "Q1.b": 2, "Q2.a": 6}})
            matrix = root / "matrices" / "run-r1-paper7"
            matrix.mkdir(parents=True)
            (matrix / "config.json").write_text(json.dumps({"code": {"a.py": "h1"}}))
            with open(matrix / "matrix.csv", "w", newline="") as f:
                w = csv.DictWriter(f, MATRIX_FIELDS)
                w.writeheader()
                common = dict(parent="base", case_run="case1", paper_id="P", course="Macro", prompt_tokens="100", completion_tokens="10", elapsed_seconds="5")
                w.writerow({**common, "model_key": "m1", "grading_status": "graded", "error_category": "", "baseline_grading_status": "graded"})
                w.writerow({**common, "model_key": "m2", "grading_status": "ungraded", "error_category": "tokenize_http_503", "baseline_grading_status": "graded"})
            harness, base, prov = convert_matrix(root, matrix)
        h = {(a.model, a.case_id): a for a in harness}
        self.assertEqual((h["m1", "p7:Q1"].score, h["m1", "p7:Q1"].max_score), (3.0, 4.0))
        self.assertEqual((h["m1", "p7:Q2"].score, h["m1", "p7:Q2"].max_score), (0.0, 6.0))
        self.assertEqual(h["m2", "p7:Q1"].failure_reason, "unreachable")
        self.assertEqual(sum(u.input_tokens for a in harness if a.model == "m1" for u in a.usage), 100)
        self.assertTrue(all(a.graded for a in base))
        self.assertTrue(prov["rubric_match"])
        self.assertEqual((prov["paper"], prov["questions"]), ("7", 2))

    def test_failure_reasons(self):
        self.assertEqual(failure_reason("tokenize_http_404"), "unreachable")
        self.assertEqual(failure_reason("http_504"), "timeout")
        self.assertEqual(failure_reason("invalid_harness_answer"), "rejected_format")
        self.assertEqual(failure_reason("http_400"), "server_error")
        self.assertEqual(failure_reason(""), "unknown")


if __name__ == "__main__":
    unittest.main()
