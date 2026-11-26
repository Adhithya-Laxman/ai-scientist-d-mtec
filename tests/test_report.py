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


if __name__ == "__main__":
    unittest.main()
