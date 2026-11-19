"""Figure descriptions: checked, and added only for models that cannot read images."""

import unittest

from ai_scientist import PipelineError
from ai_scientist.documents import PreparedPaper
from ai_scientist_harness import prompts
from ai_scientist_harness.stage import _check_figures, _with_figures

DESCRIPTION = "Figure 1: axes Real Interest Rate (0-10) and Quantity of CHF (-25 to 25); demand line from (-25,8) to (15,0)."


class FigureDescriptionTests(unittest.TestCase):
    def test_valid_descriptions_are_kept_in_page_order_and_whitespace_is_cleaned(self):
        value = {"figures": [{"page": 3, "description": DESCRIPTION}, {"page": 2, "description": "Table  2:\n" + DESCRIPTION}]}
        result = _check_figures(value, pages=4)["figures"]
        self.assertEqual([f["page"] for f in result], [2, 3])
        self.assertNotIn("\n", result[0]["description"])
        self.assertEqual(_check_figures({"figures": []}, pages=4), {"figures": []})

    def test_bad_page_numbers_short_or_missing_descriptions_are_rejected(self):
        for bad in ({"figures": [{"page": 5, "description": DESCRIPTION}]}, {"figures": [{"page": "2", "description": DESCRIPTION}]},
                    {"figures": [{"page": 2, "description": "a graph"}]}, {"figures": [{"page": 2}]}, {"pages": []}, []):
            with self.assertRaises(PipelineError):
                _check_figures(bad, pages=4)

    def test_descriptions_are_appended_to_the_text_packet_and_change_its_fingerprint(self):
        paper = PreparedPaper("d", "markdown", "Question text", (), "fp")
        figures = [{"page": 3, "description": DESCRIPTION}]
        result = _with_figures(paper, figures)
        self.assertTrue(result.markdown.startswith("Question text"))
        self.assertIn("<figure_descriptions>", result.markdown)
        self.assertIn("Page 3: Figure 1: axes Real Interest Rate", result.markdown)
        self.assertNotEqual(result.fingerprint, paper.fingerprint)
        self.assertIs(_with_figures(paper, []), paper)

    def test_the_request_asks_for_descriptions_only(self):
        self.assertIn("do\nnot solve", prompts.FIGURE_DESCRIPTIONS)
        self.assertIn('{"figures":[]}', prompts.FIGURE_DESCRIPTIONS)


if __name__ == "__main__":
    unittest.main()
