"""The solver is told which printed question an internal rubric label stands for."""

import unittest

from ai_scientist_harness import prompts
from ai_scientist_harness.stage import _ambiguous_label

LABELS = [["Q1", "single_mcq"], ["Q2", "single_mcq"], ["Q1a", "other"], ["Q1b", "text"], ["Q2a", "numeric"]]


class QuestionLabelTests(unittest.TestCase):
    def test_outline_lists_every_label_in_paper_order_with_its_type(self):
        text = prompts.outline({"qid": "Q1", "labels": LABELS})
        self.assertIn("Q1 (single_mcq); Q2 (single_mcq); Q1a (other); Q1b (text); Q2a (numeric)", text)
        self.assertIn("Q1 is an internal label", text)

    def test_outline_is_empty_without_labels_or_for_a_single_question(self):
        self.assertEqual(prompts.outline({"qid": "Q1"}), "")
        self.assertEqual(prompts.outline({"qid": "Q1", "labels": LABELS[:1]}), "")

    def test_solver_prompts_carry_the_outline_and_stay_unchanged_without_it(self):
        job = {"qid": "Q1b", "qtype": "text", "labels": LABELS}
        for template in (prompts.SOLVE, prompts.DIRECT):
            with_outline = prompts.fill(template, qid="Q1b", qtype="text", outline=prompts.outline(job))
            self.assertIn("Q1a (other); Q1b (text)", with_outline)
            self.assertNotIn("<<", with_outline.split("Return ONLY JSON")[0])
            self.assertNotIn("internal label", prompts.fill(template, qid="Q1b", qtype="text"))

    def test_label_text_is_not_expanded_as_a_placeholder(self):
        text = prompts.outline({"qid": "Q1", "labels": [["Q1", "text"], ["<<TOOLS>>", "text"]]})
        self.assertIn("<<TOOLS>> (text)", prompts.fill(prompts.SOLVE, qid="Q1", qtype="text", outline=text, tools="X"))

    def test_only_labels_that_start_another_label_are_ambiguous(self):
        ids = {label for label, _ in LABELS}
        self.assertTrue(_ambiguous_label("Q1", ids))
        self.assertTrue(_ambiguous_label("Q2", ids))
        self.assertFalse(_ambiguous_label("Q1a", ids))
        self.assertFalse(_ambiguous_label("MC1", {"MC1", "MC2", "OQ1a"}))


if __name__ == "__main__":
    unittest.main()
