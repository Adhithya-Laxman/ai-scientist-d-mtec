"""Type-specific answer example, drawing instruction and the short-paper rule."""

import json
import unittest

from ai_scientist_harness import prompts
from ai_scientist_harness import stage


def example(qtype):
    text = prompts.fill(prompts.DIRECT, qid="Q7", qtype=qtype)
    start = text.index('"final_answer":') + len('"final_answer":')
    return json.loads(text[start:text.index(',\n"unit"', start)])


class AnswerExampleTests(unittest.TestCase):
    def test_example_matches_the_question_type(self):
        self.assertEqual(example("single_mcq"), "B")
        self.assertIs(example("true_false"), True)
        self.assertEqual(example("multiple_select"), ["A", "C"])
        self.assertEqual(example("matching"), {"1": "C", "2": "A"})
        self.assertEqual(example("numeric"), 12.5)

    def test_open_questions_never_show_an_option_letter(self):
        for qtype in ("text", "other", "unknown-type", None):
            self.assertEqual(example(qtype), "Your complete answer in words")
        for template in (prompts.DIRECT, prompts.CHECK, prompts.FORMAT):
            text = prompts.fill(template, qid="Q7", qtype="other", draft="d")
            self.assertNotIn('"final_answer":"B"', text)
            self.assertNotIn("<<EXAMPLE>>", text)

    def test_solver_prompts_tell_how_to_answer_drawing_questions(self):
        for template in (prompts.SOLVE, prompts.DIRECT):
            self.assertIn("describe the\nfigure in words", prompts.fill(template, qid="Q7", qtype="other"))

    def test_short_paper_threshold(self):
        self.assertEqual(stage.FULL_PAPER_PAGES, 6)


if __name__ == "__main__":
    unittest.main()
