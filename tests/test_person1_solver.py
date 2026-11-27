"""Synthetic tests for Person 1 Solver Runtime: solve(case, policy) -> Attempt."""

import asyncio
import json
import unittest

from ai_scientist_harness.graph import Attempt, Policy, solve


class MockCalls:
    """Mock LLM caller producing deterministic synthetic responses without I/O."""

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.call_history = []
        self.question_text = "Question 1\nCalculate the net profit margin.\n(a) Revenue\n(b) Margin"

    async def text(self, prompt, step):
        self.call_history.append((step, prompt))
        resp = self.responses.get(step, {"status": "success", "text": "Draft solution.\n```calc\n10 + 20\n```\nFinal answer: 30", "error_category": ""})
        return resp

    async def final(self, prompt, step):
        self.call_history.append((step, prompt))
        resp = self.responses.get(step, {
            "answer": {
                "question_id": "Q1",
                "final_answer": "30",
                "unit": "%",
                "worked_solution": "10 + 20 = 30",
                "answerable": True,
                "limitation": "",
            },
            "error_category": "",
            "text": "Answer transfer JSON",
        })
        return resp

    async def search(self, queries):
        return "Synthetic search result."


class Person1SolverTests(unittest.IsolatedAsyncioTestCase):

    async def test_policy_hashing_and_conversion(self):
        policy = Policy(
            version="v1",
            context_strategy="c3",
            prompt_identifiers={"solve": "standard", "critique": "textgrad"},
            tools=("calculator",),
            review_limit=1,
            budget_settings={"max_calc_rounds": 2, "max_revisions": 1},
        )
        self.assertTrue(len(policy.policy_hash) > 0)
        restored = Policy.from_dict(policy.to_dict())
        self.assertEqual(restored.policy_hash, policy.policy_hash)
        variant = policy.to_variant("test-variant")
        self.assertTrue(variant.calculator)
        self.assertTrue(variant.c3)
        self.assertTrue(variant.critique)
        self.assertEqual(variant.max_revisions, 1)
        self.assertEqual(variant.max_calc_rounds, 2)

    async def test_solve_direct_success(self):
        case = {
            "case_id": "Q1",
            "question_type": "numeric",
            "model": "synthetic-model",
            "labels": [("Q1", "numeric")],
            "locator": "Calculate net profit",
            "context": ["Margin = Net Profit / Revenue."],
        }
        policy = Policy(tools=(), review_limit=0, context_strategy="c3")

        calls = MockCalls({
            "solve-0": {
                "status": "success",
                "text": "Draft worked solution.\nFinal answer: 50",
                "error_category": "",
                "prompt_tokens": 120,
                "completion_tokens": 45,
            },
            "check": {
                "answer": {
                    "question_id": "Q1",
                    "final_answer": "50",
                    "unit": "CHF",
                    "worked_solution": "Draft worked solution.",
                    "answerable": True,
                    "limitation": "",
                },
                "error_category": "",
                "prompt_tokens": 90,
                "completion_tokens": 30,
            },
        })

        attempt = await solve(case, policy, calls)
        self.assertIsInstance(attempt, Attempt)
        self.assertEqual(attempt.case_id, "Q1")
        self.assertEqual(attempt.model, "synthetic-model")
        self.assertEqual(attempt.status, "success")
        self.assertIsNotNone(attempt.answer)
        self.assertEqual(attempt.answer["final_answer"], "50")
        self.assertIn("solve-0", attempt.usage_by_stage)
        self.assertEqual(attempt.usage_by_stage["solve-0"]["prompt_tokens"], 120)
        self.assertEqual(attempt.usage_by_stage["solve-0"]["completion_tokens"], 45)
        self.assertIsInstance(attempt.usage_by_stage["solve-0"]["duration_seconds"], float)
        self.assertIn("Margin = Net Profit / Revenue.", calls.call_history[0][1])
        self.assertEqual(attempt.to_dict()["case_id"], "Q1")

    async def test_solve_textgrad_critique_triggered_on_issue(self):
        case = {
            "case_id": "Q1",
            "question_type": "numeric",
            "model": "synthetic-model",
        }
        policy = Policy(
            tools=(),
            review_limit=1,
            prompt_identifiers={"solve": "standard", "critique": "textgrad"},
            budget_settings={"max_revisions": 1},
        )

        calls = MockCalls({
            "solve-0": {"status": "success", "text": "Wrong initial draft.", "error_category": ""},
            "check": {
                # Missing final answer triggers deterministic check failure
                "answer": {
                    "question_id": "Q1",
                    "final_answer": None,
                    "unit": "",
                    "worked_solution": "",
                    "answerable": True,
                    "limitation": "",
                },
                "error_category": "",
            },
            "critique-0": {
                "status": "success",
                "text": "CRITIQUE:\n- Missing final answer: Must provide the final numerical value.",
                "error_category": "",
            },
            "revise-1-0": {
                "status": "success",
                "text": "Corrected solution.\nFinal answer: 100",
                "error_category": "",
            },
            "check-1": {
                "answer": {
                    "question_id": "Q1",
                    "final_answer": "100",
                    "unit": "",
                    "worked_solution": "Corrected solution.",
                    "answerable": True,
                    "limitation": "",
                },
                "error_category": "",
            },
        })

        attempt = await solve(case, policy, calls)
        self.assertEqual(attempt.status, "success")
        self.assertEqual(attempt.answer["final_answer"], "100")
        self.assertEqual(attempt.revisions, 1)
        critique_steps = [s for s in attempt.stage_traces if "critique" in s.get("step", "")]
        self.assertTrue(len(critique_steps) > 0)

    async def test_solve_textgrad_critique_early_stop(self):
        case = {"case_id": "Q1", "question_type": "numeric", "model": "synthetic-model"}
        policy = Policy(tools=(), review_limit=1)
        calls = MockCalls({
            "solve-0": {"status": "success", "text": "Good draft.\nFinal answer: 30", "error_category": ""},
            "check": {
                "answer": {
                    "question_id": "Q1",
                    "final_answer": "30",
                    "unit": "%",
                    "worked_solution": "10 + 20 = 30",
                    "answerable": True,
                    "limitation": "",
                },
                "error_category": "",
            },
            "critique-0": {
                "status": "success",
                "text": "CRITIQUE: NO_ISSUES_FOUND",
                "error_category": "",
            },
        })

        attempt = await solve(case, policy, calls)
        self.assertEqual(attempt.status, "success")
        self.assertEqual(attempt.revisions, 0)
        self.assertFalse(any("revise" in step for step, _ in calls.call_history))

    async def test_solve_requires_calls_adapter(self):
        with self.assertRaises(ValueError):
            await solve({"case_id": "Q1"}, Policy())

    async def test_solve_handles_model_failure(self):
        case = {"case_id": "Q2", "question_type": "text"}
        policy = Policy(tools=(), review_limit=0)
        calls = MockCalls({
            "solve-0": {"status": "error", "text": "", "error_category": "empty_answer"},
            "format": {"answer": None, "error_category": "empty_answer"},
        })

        attempt = await solve(case, policy, calls)
        self.assertEqual(attempt.status, "error")
        self.assertIsNone(attempt.answer)
        self.assertEqual(attempt.error_category, "empty_answer")


if __name__ == "__main__":
    unittest.main()
