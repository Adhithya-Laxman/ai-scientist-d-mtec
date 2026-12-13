"""The report is one self-contained page that shows the evaluator's numbers."""
import unittest

from ai_scientist_eval.fake import FakePolicy, FakeSetup, make_attempts
from ai_scientist_eval.metrics import compare
from ai_scientist_eval.report import build


class Report(unittest.TestCase):
    def test_page_is_self_contained_and_shows_the_comparison(self):
        setup = FakeSetup(seed=2)
        base = make_attempts(setup, FakePolicy("base", failure_rates={"timeout": 0.1}))
        better = make_attempts(setup, FakePolicy("better", effect=0.1, review_passes=1, review_fix=0.3))
        page = build(base, [better], provenance=[{"paper": "7", "course": "Macro", "questions": 3, "rubric_match": True}])
        c = compare(better, base)
        self.assertTrue(page.startswith("<!DOCTYPE html>"))
        self.assertIn(f"{100 * c['mean_delta']:+.1f}", page)
        self.assertIn("Review pass", page)
        self.assertIn("Provenance", page)
        for external in ("<script src", "http://", "https://", "<link"):
            self.assertNotIn(external, page)

    def test_unknown_usage_shows_as_unknown_not_zero(self):
        from ai_scientist_eval.schema import Attempt, StageUsage
        def one(policy, usage):
            a = Attempt(case_id="p1:Q1", task_family="f", split="test", model="m", policy_id=policy, usage=usage)
            a.graded, a.score, a.max_score = True, 1.0, 2.0
            return [a]
        page = build(one("base", []), [one("run", [StageUsage("draft", None, 100, 10, 3600.0)])])
        row = page[page.index("<td>run</td>"):].split("</tr>")[0]
        self.assertIn("<td>unknown</td>", row)   # requests were never recorded
        self.assertIn("<td>100</td>", row)
        self.assertIn("usage not recorded", page)  # the baseline has no usage at all


if __name__ == "__main__":
    unittest.main()
