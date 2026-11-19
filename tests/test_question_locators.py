"""The solver is shown the first printed words of its question, checked against the paper."""

import unittest

from ai_scientist import PipelineError
from ai_scientist_harness import prompts
from ai_scientist_harness.stage import _locate

PAPER = """## Page 1
# Problem Set
## 1 Multiple Choice
1. A primary reason why nations conduct international trade is because:
2. A tariff benefits domestic producers because of the following reason:
## 2 Open Questions
1. Consider a hypothetical open economy with the following table.
(a) Given the information in the table, label the axes and plot supply.
(b) In the following figure, plot the rela-
tionship between the real interest rate and net capital outflow.
"""
ORDER = ["Q1", "Q2", "Q1a", "Q1b"]


def value(*quotes):
    return {"questions": [{"id": qid, "quote": quote} for qid, quote in zip(ORDER, quotes)]}


GOOD = ("1. A primary reason why nations conduct international trade", "2. A tariff benefits domestic producers because",
        "(a) Given the information in the table, label the axes", "(b) In the following figure, plot the relationship between")


class QuestionLocatorTests(unittest.TestCase):
    def test_quotes_found_in_paper_order_are_accepted_despite_formatting_and_line_breaks(self):
        result = _locate(value(*GOOD), ORDER, PAPER)
        self.assertEqual([q["id"] for q in result["questions"]], ORDER)
        self.assertTrue(result["questions"][3]["quote"].startswith("(b) In the following figure"))

    def test_a_label_mapped_to_a_later_question_out_of_order_is_rejected(self):
        swapped = (GOOD[0], "1. Consider a hypothetical open economy with the following", "2. A tariff benefits domestic producers because", GOOD[3])
        with self.assertRaises(PipelineError):
            _locate(value(*swapped), ORDER, PAPER)

    def test_invented_short_duplicate_or_missing_quotes_are_rejected(self):
        for bad in ((GOOD[0], GOOD[1], "(a) Compute the total surplus of the apple market", GOOD[3]),
                    (GOOD[0], GOOD[1], "(a)", GOOD[3]),
                    (GOOD[0], GOOD[0], GOOD[2], GOOD[3])):
            with self.assertRaises(PipelineError):
                _locate(value(*bad), ORDER, PAPER)
        with self.assertRaises(PipelineError):
            _locate({"questions": value(*GOOD)["questions"][:3]}, ORDER, PAPER)

    def test_solver_prompt_names_the_first_words_and_has_no_way_out(self):
        job = {"qid": "Q1b", "qtype": "other", "labels": [[q, "other"] for q in ORDER], "locator": GOOD[3]}
        text = prompts.fill(prompts.SOLVE, qid="Q1b", qtype="other", outline=prompts.outline(job))
        self.assertIn('Q1b is the question or part that begins: "(b) In the following figure', text)
        self.assertIn("Answer that question and no other.", text)
        self.assertNotIn("not on the supplied pages", text)
        self.assertNotIn("<<", text)

    def test_without_a_locator_the_label_outline_still_works(self):
        job = {"qid": "Q1b", "qtype": "other", "labels": [[q, "other"] for q in ORDER]}
        text = prompts.outline(job)
        self.assertIn("Q1a (other); Q1b (other)", text)
        self.assertNotIn("begins:", text)


if __name__ == "__main__":
    unittest.main()
