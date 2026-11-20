"""The harness calculator evaluates arithmetic only; it never executes code."""

import math
import unittest

from ai_scientist_harness.calculator import CalculatorError, evaluate, extract_blocks, run_blocks


class CalculatorTests(unittest.TestCase):
    def test_assignments_and_expressions_report_values_in_order(self):
        report = evaluate("price = 1200\ngrowth = 0.05\nprice * (1 + growth) ** 2")
        self.assertEqual([label for label, _ in report], ["price", "growth", "price * (1 + growth) ** 2"])
        self.assertEqual(report[0][1], 1200)
        self.assertAlmostEqual(report[2][1], 1323.0)

    def test_finance_helpers_match_textbook_formulas(self):
        values = dict(evaluate(
            "a = npv(0.1, [-100, 60, 60])\n"
            "b = irr([-100, 60, 60])\n"
            "c = annuity_pv(0.05, 10, 1000)\n"
            "d = annuity_fv(0.05, 10, 1000)\n"
            "e = annuity_payment(0.05, 10, c)"))
        self.assertAlmostEqual(values["a"], -100 + 60 / 1.1 + 60 / 1.21)
        self.assertAlmostEqual(npv_at(values["b"]), 0, places=6)
        self.assertAlmostEqual(values["c"], 1000 * (1 - 1.05 ** -10) / 0.05)
        self.assertAlmostEqual(values["d"], 1000 * (1.05 ** 10 - 1) / 0.05)
        self.assertAlmostEqual(values["e"], 1000)

    def test_comprehensions_subscripts_and_math_functions(self):
        values = dict(evaluate(
            "cf = [100, 200, 300]\n"
            "pv = sum(x / 1.08 ** t for t, x in enumerate(cf, 1))\n"
            "first = cf[0]\n"
            "root = sqrt(16) + log(e) + max(cf)"))
        self.assertAlmostEqual(values["pv"], 100 / 1.08 + 200 / 1.08 ** 2 + 300 / 1.08 ** 3)
        self.assertEqual(values["first"], 100)
        self.assertAlmostEqual(values["root"], 4 + 1 + 300)

    def test_code_execution_attempts_are_rejected(self):
        for source in (
            "import os",
            "__import__('os').system('true')",
            "(1).__class__",
            "open('x')",
            "eval('1')",
            "exec('1')",
            "def f():\n    return 1",
            "lambda: 1",
            "while True:\n    pass",
            "x = 'text'",
            "(" * 3000 + "1" + ")" * 3000,
            "f'{1}'",
            "[].append(1)",
        ):
            with self.subTest(source=source):
                with self.assertRaises(CalculatorError):
                    evaluate(source)

    def test_resource_limits_stop_runaway_expressions(self):
        for source in ("10 ** 10 ** 10", "2 ** 5000", "sum(range(10 ** 9))", "[0] * (10 ** 9)",
                       "x = 1\n" * 300, "9" * 400):
            with self.subTest(source=source[:30]):
                with self.assertRaises(CalculatorError):
                    evaluate(source)

    def test_division_by_zero_and_unknown_names_are_reported_not_raised_from_blocks(self):
        text = run_blocks(["1 / 0", "undefined_name + 1", "x = 2 + 2"])
        self.assertIn("block 1: error", text)
        self.assertIn("block 2: error", text)
        self.assertIn("x = 4", text)

    def test_incompatible_comparison_is_a_tool_error_and_later_blocks_continue(self):
        text = run_blocks(["[1, 2] < 0", "2 + 3"])
        self.assertIn("block 1: error", text)
        self.assertIn("2 + 3 = 5", text)

    def test_blocks_are_extracted_only_from_calc_fences(self):
        reply = "Work:\n```calc\na = 2 * 3\n```\nnot this:\n```python\nimport os\n```\n```calc\nb = a + 1\n```"
        self.assertEqual(extract_blocks(reply), ["a = 2 * 3", "b = a + 1"])
        self.assertEqual(extract_blocks("no tools used"), [])

    def test_blocks_in_one_round_share_variables(self):
        text = run_blocks(["a = 2 * 3", "b = a + 1"])
        self.assertIn("b = 7", text)


def npv_at(rate):
    return -100 + 60 / (1 + rate) + 60 / (1 + rate) ** 2


if __name__ == "__main__":
    unittest.main()
