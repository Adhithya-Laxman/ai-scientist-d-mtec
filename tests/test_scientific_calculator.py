"""Scientific operations use synthetic numbers and the existing calc grammar."""

import json
import subprocess
import unittest
from unittest.mock import patch

from ai_scientist_harness.calculator import CalculatorError, evaluate, run_blocks


class ScientificCalculatorTests(unittest.TestCase):
    def value(self, source):
        return evaluate(source)[-1][1]

    def test_all_real_polynomial_roots_and_multiplicities(self):
        self.assertEqual(self.value("poly_roots([1, 0, -4])"), [-2.0, 2.0])
        self.assertEqual(self.value("poly_roots([1, -2, 1])"), [1.0, 1.0])
        self.assertEqual(self.value("poly_roots([1, 0, 4])"), [])

    def test_polynomial_calculus_and_chained_state(self):
        self.assertEqual(self.value("d = poly_diff([-1, 80, 0])\npoly_roots(d)"), [40.0])
        self.assertEqual(self.value("poly_diff([7])"), [0])
        self.assertAlmostEqual(self.value("poly_integral([3, 0, 0], 0, 2)"), 8)

    def test_matrix_solution_satisfies_original_equations(self):
        x, y = self.value("linear_solve([[2, 1], [1, -1]], [7, 2])")
        self.assertAlmostEqual(2*x+y, 7)
        self.assertAlmostEqual(x-y, 2)

    def test_normal_probability_and_critical_value(self):
        self.assertAlmostEqual(self.value("normal_cdf(0)"), 0.5)
        self.assertAlmostEqual(self.value("normal_ppf(0.975)"), 1.959963984540054)
        self.assertAlmostEqual(self.value("normal_cdf(normal_ppf(0.9, 10, 2), 10, 2)"), 0.9)

    def test_limits_and_invalid_inputs_return_explicit_errors(self):
        for source in (
            "poly_roots([0, 0])", "poly_roots([1 for n in range(10)])",
            "linear_solve([[1, 2], [2, 4]], [1, 2])", "linear_solve([[1, 2]], [1])",
            "normal_ppf(1)", "normal_cdf(0, 0, 0)", "poly_diff([10**20])",
            "poly_roots([1e-320, 1])", "poly_roots('x**2-4')",
        ):
            with self.subTest(source=source):
                with self.assertRaises(CalculatorError):
                    self.value(source)

    def test_timeout_is_a_tool_error_and_later_blocks_still_work(self):
        with patch('ai_scientist_harness.scientific_calculator.subprocess.run',
                   side_effect=subprocess.TimeoutExpired('scientific_calculator', 8)):
            text = run_blocks(["poly_roots([1, 0, -4])", "2 + 3"])
        self.assertIn('scientific calculation timed out', text)
        self.assertIn('2 + 3 = 5', text)

    def test_subprocess_receives_no_credentials_or_model_code(self):
        response = subprocess.CompletedProcess([], 0, json.dumps({'value': [2.0]}), '')
        with patch('ai_scientist_harness.scientific_calculator.subprocess.run', return_value=response) as run:
            self.assertEqual(self.value("poly_roots([1, -2])"), [2.0])
        args = run.call_args
        self.assertIn('-I', args.args[0])
        self.assertEqual(set(args.kwargs['env']), {'PATH', 'LANG', 'PYTHONDONTWRITEBYTECODE'})
        self.assertEqual(json.loads(args.kwargs['input']), {'operation':'poly_roots','arguments':[[1,-2]]})

    def test_malformed_worker_output_does_not_become_a_result(self):
        response = subprocess.CompletedProcess([], 0, '{"value":NaN}', '')
        with patch('ai_scientist_harness.scientific_calculator.subprocess.run', return_value=response):
            with self.assertRaises(CalculatorError):
                self.value("normal_cdf(0)")

    def test_comprehensions_cannot_launch_unbounded_scientific_processes(self):
        response = subprocess.CompletedProcess([], 0, '{"value":0.5}', '')
        with patch('ai_scientist_harness.scientific_calculator.subprocess.run', return_value=response) as run:
            with self.assertRaisesRegex(CalculatorError, 'at most eight'):
                self.value("[normal_cdf(x) for x in range(1000)]")
        self.assertEqual(run.call_count, 8)


if __name__ == '__main__':
    unittest.main()
