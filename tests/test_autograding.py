"""Invented grading guides exercise the actual toolkit, without project data."""

import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ai_scientist import PipelineError
from ai_scientist.autograding import freeze_rubric, score_objective


TOOLKIT = Path(__file__).resolve().parents[2] / "command_line_scoring"


def guide():
    return {"questions": [{"id": "Q1", "type": "single_mcq", "visual_dependency": True}],
            "reference_matches": True, "provided_rules_preserved": True,
            "criteria": [{"rubric_item": "Q1.answer", "rubric_name": "Selected option",
                "max_points": 3, "part_id": "Q1", "problem_id": "Q1", "score_mode": "allowed",
                "allowed_points": [0, 3], "notes": "Select the reference option.", "dependencies": [],
                "question_id": "Q1", "method": "choice", "expected": "B", "rule": "exact",
                "source_pages": [{"role": "solutions", "page": 1}]}]}


class AutoGradingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        subprocess.run(["git", "init", "--quiet", str(self.repo)], check=True)
        (self.repo / ".gitignore").write_text("data/\nresults/\n")

    def test_freezes_weights_and_provided_status_and_scores_against_the_full_maximum(self):
        directory = self.repo / "results/pipeline/synthetic/rubric"
        frozen = freeze_rubric(self.repo, directory, "invented", guide(), provided=True,
                              pages={"questions": 1, "solutions": 1, "rubrics": 1}, toolkit=TOOLKIT)
        self.assertEqual(frozen["rubric_source"], "RUBRICS PROVIDED")
        self.assertEqual(frozen["total_max_points"], 3)
        score, pending = score_objective(frozen, {"Q1": {"final_answer": "b", "answerable": True}})
        self.assertFalse(pending)
        self.assertEqual(score[0]["awarded_points"], 3)
        missing, _ = score_objective(frozen, {})
        self.assertEqual((missing[0]["max_points"], missing[0]["awarded_points"]), (3, 0))
        self.assertEqual(json.loads((directory / "rubric_manifest.json").read_text())["expected_total_max_points"], 3)
        changed = copy.deepcopy(guide())
        changed["criteria"][0]["max_points"] = 4
        with self.assertRaises(PipelineError):
            freeze_rubric(self.repo, directory, "invented", changed, provided=True,
                              pages={"questions": 1, "solutions": 1, "rubrics": 1}, toolkit=TOOLKIT)

    def test_choice_label_wrapping_is_harmless_but_nonmatching_work_needs_reference_judging(self):
        item = {**guide()["criteria"][0], "expected": "2"}
        local, pending = score_objective({"criteria": [item]},
            {"Q1": {"answerable": True, "final_answer": "(2)", "worked_solution": "Selected option two."}})
        self.assertEqual(local[0]["awarded_points"], 3)
        self.assertFalse(pending)
        local, pending = score_objective({"criteria": [item]},
            {"Q1": {"answerable": True, "final_answer": "B", "worked_solution": "The second printed option is the selected answer."}})
        self.assertFalse(local)
        self.assertEqual(pending, [item])
        local, pending = score_objective({"criteria": [item]}, {"Q1": {"answerable": True, "final_answer": "B"}})
        self.assertEqual(local[0]["awarded_points"], 0)
        self.assertFalse(pending)

    def test_typed_checks_handle_sets_pairs_boolean_tolerances_units_and_semantic_work(self):
        cases = [
            ("boolean", True, "TRUE", {}, 3),
            ("set", ["A", "C"], ["c", "a"], {}, 3),
            ("set", ["A", "C"], ["A", "D"], {"rule": "proportional"}, 0),
            ("matching", {"a": "2", "b": "1"}, {"a": "2", "b": "3"}, {"rule": "proportional"}, 1.5),
            ("numeric", 2, "200.1", {"absolute_tolerance": .01, "relative_tolerance": 0,
                                     "unit_scales": {"m": 1, "cm": .01}}, 3),
            ("numeric", 2, "NaN", {"absolute_tolerance": .01, "relative_tolerance": 0,
                                   "unit_scales": {"m": 1}}, 0),
        ]
        for method, expected, actual, extra, points in cases:
            with self.subTest(method=method, actual=actual):
                item = {**guide()["criteria"][0], "method": method, "expected": expected, **extra}
                scores, _ = score_objective({"criteria": [item]},
                    {"Q1": {"final_answer": actual, "unit": "cm", "answerable": True}})
                self.assertEqual(scores[0]["awarded_points"], points)
        item = {**guide()["criteria"][0], "method": "judge"}
        scores, pending = score_objective({"criteria": [item]}, {"Q1": {"answerable": True}})
        self.assertFalse(scores)
        self.assertEqual(pending, [item])

    def test_invalid_answer_keys_and_unimplemented_policies_are_not_frozen(self):
        cases = [
            {"method": "numeric", "expected": "NaN"},
            {"method": "numeric", "expected": 2, "absolute_tolerance": -1},
            {"method": "numeric", "expected": 2, "unit_scales": {"cm": 0}},
            {"method": "boolean", "expected": "probably"},
            {"method": "set", "expected": ["A", "a"]},
            {"method": "matching", "expected": {}},
            {"rule": "half-credit-for-anything"},
            {"source_pages": [{"role": "solutions", "page": 2}]},
        ]
        for index, change in enumerate(cases):
            draft = guide()
            draft["criteria"][0].update(change)
            with self.subTest(change=change), self.assertRaises(PipelineError):
                freeze_rubric(self.repo, self.repo / "results" / str(index), "invented", draft,
                              provided=False, pages={"questions": 1, "solutions": 1}, toolkit=TOOLKIT)

    def test_partial_work_still_reaches_the_judge_when_the_final_answer_is_unsolved(self):
        item = {**guide()["criteria"][0], "method": "judge"}
        grades, pending = score_objective({"criteria": [item]},
            {"Q1": {"answerable": False, "final_answer": None, "worked_solution": "An incomplete but relevant method."}})
        self.assertFalse(grades)
        self.assertEqual(pending, [item])


if __name__ == "__main__":
    unittest.main()
