"""The converter turns a (tiny, invented) matrix run into per-question attempts correctly."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from ai_scientist_eval.from_results import convert_matrix, failure_reason
from ai_scientist_eval.metrics import compare, evaluate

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

    def make_matrix(self, root, rows, name="run-r1-paper7"):
        matrix = root / "matrices" / name
        matrix.mkdir(parents=True)
        (matrix / "config.json").write_text(json.dumps({"code": {"a.py": "h1"}}))
        with open(matrix / "matrix.csv", "w", newline="") as f:
            w = csv.DictWriter(f, MATRIX_FIELDS + ["combination"])
            w.writeheader()
            for r in rows:
                w.writerow({"parent": "base", "paper_id": "P", "course": "Macro", "grading_status": "graded",
                            "error_category": "", "baseline_grading_status": "graded", "prompt_tokens": "100",
                            "completion_tokens": "10", "elapsed_seconds": "5", **r})
        return matrix

    def test_each_combination_reads_its_own_run(self):
        """A perfect condition and a zero condition stay distinct; the baseline is not repeated."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_paper(root, "caseA", {"m1": {"Q1.a": 2, "Q1.b": 2, "Q2.a": 6}})
            write_paper(root, "caseB", {"m1": {"Q1.a": 0, "Q1.b": 0, "Q2.a": 0}})
            write_paper(root, "base", {"m1": {"Q1.a": 1, "Q1.b": 1, "Q2.a": 3}})
            matrix = self.make_matrix(root, [dict(model_key="m1", combination="calc", case_run="caseA"),
                                             dict(model_key="m1", combination="web", case_run="caseB")])
            harness, base, prov = convert_matrix(root, matrix)
        scores = {(a.policy_id, a.case_id): a.score for a in harness}
        self.assertEqual(scores["c3-branch:calc", "p7:Q1"], 4.0)
        self.assertEqual(scores["c3-branch:web", "p7:Q1"], 0.0)
        self.assertEqual(len(harness), 4)
        self.assertEqual(len(base), 2)  # once per model and question
        self.assertEqual({c["combination"] for c in prov["case_runs"]}, {"calc", "web"})
        for policy in ("c3-branch:calc", "c3-branch:web"):
            run = [a for a in harness if a.policy_id == policy]
            self.assertEqual(compare(run, base, n_boot=0)["pairs"], 2)

    def test_combination_identity_is_stable_in_single_and_multiple_case_matrices(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_paper(root, "caseA", {"m1": {"Q1.a": 2, "Q1.b": 2, "Q2.a": 6}})
            write_paper(root, "caseB", {"m1": {"Q1.a": 0, "Q1.b": 0, "Q2.a": 0}})
            write_paper(root, "base", {"m1": {"Q1.a": 1, "Q1.b": 1, "Q2.a": 3}})
            calc = dict(model_key="m1", combination="calc", case_run="caseA")
            single = self.make_matrix(root, [calc])
            multiple = self.make_matrix(root, [calc, dict(model_key="m1", combination="web", case_run="caseB")],
                                        "run-r1-paper8")
            harness, _, prov = convert_matrix(root, single)
            combined, _, _ = convert_matrix(root, multiple)
        self.assertEqual({a.policy_id for a in harness}, {"c3-branch:calc"})
        self.assertEqual(prov["case_runs"][0]["policy_id"], "c3-branch:calc")
        self.assertEqual({a.policy_id for a in combined}, {"c3-branch:calc", "c3-branch:web"})

    def test_command_keeps_single_combination_papers_in_separate_policy_files(self):
        from ai_scientist_eval.from_results import main
        from ai_scientist_eval.schema import load_attempts
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_paper(root, "caseA", {"m1": {"Q1.a": 2, "Q1.b": 2, "Q2.a": 6}})
            write_paper(root, "caseB", {"m1": {"Q1.a": 0, "Q1.b": 0, "Q2.a": 0}})
            write_paper(root, "base", {"m1": {"Q1.a": 1, "Q1.b": 1, "Q2.a": 3}})
            for paper, combination, case in ((7, "calc", "caseA"), (8, "web", "caseB"), (9, "calc", "caseA")):
                matrix = self.make_matrix(root, [dict(model_key="m1", combination=combination, case_run=case)],
                                          f"final-c3-calc-web-rag-r1-paper{paper}")
                (matrix / "status.json").write_text("{}")
            out = root / "out"
            main([str(root), str(out)])
            calc = load_attempts(out / "c3-branch__calc.jsonl")
            web = load_attempts(out / "c3-branch__web.jsonl")
            self.assertEqual({a.case_id for a in calc}, {"p7:Q1", "p7:Q2", "p9:Q1", "p9:Q2"})
            self.assertEqual({a.case_id for a in web}, {"p8:Q1", "p8:Q2"})
            self.assertEqual({a.policy_id for a in calc}, {"c3-branch:calc"})
            self.assertEqual({a.policy_id for a in web}, {"c3-branch:web"})
            self.assertFalse((out / "c3-branch.jsonl").exists())

    def test_more_than_one_paper_or_a_repeated_model_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_paper(root, "caseA", {"m1": {"Q1.a": 2, "Q1.b": 2, "Q2.a": 6}})
            write_paper(root, "base", {"m1": {"Q1.a": 1, "Q1.b": 1, "Q2.a": 3}})
            two_papers = self.make_matrix(root, [dict(model_key="m1", case_run="caseA"),
                                                 dict(model_key="m2", case_run="caseA", paper_id="P2")], "a-paper7")
            repeated = self.make_matrix(root, [dict(model_key="m1", case_run="caseA"),
                                               dict(model_key="m1", case_run="caseA")], "b-paper7")
            with self.assertRaises(ValueError):
                convert_matrix(root, two_papers)
            with self.assertRaises(ValueError):
                convert_matrix(root, repeated)

    def test_command_skips_a_bad_matrix_and_converts_the_rest(self):
        from ai_scientist_eval.from_results import main
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_paper(root, "caseA", {"m1": {"Q1.a": 2, "Q1.b": 2, "Q2.a": 6}})
            write_paper(root, "base", {"m1": {"Q1.a": 1, "Q1.b": 1, "Q2.a": 3}})
            good = self.make_matrix(root, [dict(model_key="m1", case_run="caseA")], "final-c3-calc-web-rag-r1-paper7")
            bad = self.make_matrix(root, [dict(model_key="m1", case_run="caseA"),
                                          dict(model_key="m2", case_run="caseA", paper_id="P2")], "final-c3-calc-web-rag-r1-paper8")
            for m in (good, bad):
                (m / "status.json").write_text("{}")
            main([str(root), str(root / "out")])
            provenance = json.loads((root / "out/provenance.json").read_text())
            self.assertEqual([p["paper"] for p in provenance], ["7"])
            self.assertTrue((root / "out/c3-branch__caseA.jsonl").exists())

    def test_unrecorded_usage_stays_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_paper(root, "caseA", {"m1": {"Q1.a": 2, "Q1.b": 2, "Q2.a": 6}})
            write_paper(root, "base", {"m1": {"Q1.a": 1, "Q1.b": 1, "Q2.a": 3}})
            matrix = self.make_matrix(root, [dict(model_key="m1", case_run="caseA", prompt_tokens="", completion_tokens="")])
            harness, _, _ = convert_matrix(root, matrix)
        (u,) = [u for a in harness for u in a.usage]
        self.assertEqual((u.requests, u.input_tokens, u.output_tokens, u.seconds), (None, None, None, 5.0))
        cost = evaluate(harness, n_boot=0)["cost"]
        self.assertIn("draft", cost["by_stage"])
        self.assertIsNone(cost["total"]["requests"])
        self.assertIsNone(cost["total"]["input_tokens"])
        self.assertEqual(cost["total"]["seconds"], 5.0)

    def test_failure_reasons(self):
        self.assertEqual(failure_reason("tokenize_http_404"), "unreachable")
        self.assertEqual(failure_reason("http_504"), "timeout")
        self.assertEqual(failure_reason("invalid_harness_answer"), "rejected_format")
        self.assertEqual(failure_reason("http_400"), "server_error")
        self.assertEqual(failure_reason(""), "unknown")


if __name__ == "__main__":
    unittest.main()
