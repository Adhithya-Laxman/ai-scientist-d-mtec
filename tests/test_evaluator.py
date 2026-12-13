"""The evaluator must find what was put into the fake data, and follow the shared rules."""
import json
from pathlib import Path
import tempfile
import unittest

from ai_scientist_eval import Attempt, Policy, compare, evaluate, leak_check, load_attempts, save_attempts
from ai_scientist_eval.fake import FakePolicy, FakeSetup, make_attempts
from ai_scientist_eval.schema import FormatError, Review

SETUP = FakeSetup(seed=1)


def att(model, case, score, policy="p", family="f", split="test", graded=True, **kw):
    a = Attempt(case_id=case, task_family=family, split=split, model=model, policy_id=policy, **kw)
    if graded:
        a.graded, a.score, a.max_score = True, score, 4.0
    return a


class KnownEffects(unittest.TestCase):
    def test_finds_a_known_gain_inside_its_interval(self):
        base = make_attempts(SETUP, FakePolicy("base"))
        better = make_attempts(SETUP, FakePolicy("better", effect=0.10))
        c = compare(better, base, n_boot=1000)
        self.assertEqual(c["pairs"], len(base))
        self.assertAlmostEqual(c["mean_delta"], 0.10, delta=0.03)
        self.assertLess(c["ci95"][0], c["mean_delta"])
        self.assertGreater(c["ci95"][0], 0)
        self.assertGreater(c["wins"], c["losses"])

    def test_no_effect_gives_an_interval_around_zero(self):
        a = make_attempts(SETUP, FakePolicy("a"))
        b = make_attempts(SETUP, FakePolicy("b"))
        c = compare(b, a, n_boot=1000)
        self.assertLess(c["ci95"][0], 0)
        self.assertGreater(c["ci95"][1], 0)

    def test_family_effect_shows_in_that_family_only(self):
        base = make_attempts(SETUP, FakePolicy("base", noise=0.0))
        c3 = make_attempts(SETUP, FakePolicy("c3", noise=0.0, family_effect={"graph-reading": -0.2}))
        fam = compare(c3, base, n_boot=0)["by_family"]
        self.assertLess(fam["graph-reading"]["mean_delta"], -0.1)
        self.assertEqual(fam["arithmetic"]["mean_delta"], 0)

    def test_overfitting_shows_as_search_minus_test_gap(self):
        over = make_attempts(SETUP, FakePolicy("over", search_bonus=0.15))
        fair = make_attempts(SETUP, FakePolicy("fair"))
        self.assertGreater(evaluate(over, n_boot=0)["by_split"]["search_minus_test"],
                           evaluate(fair, n_boot=0)["by_split"]["search_minus_test"] + 0.08)


class MatchedPairsAndCoverage(unittest.TestCase):
    def test_only_pairs_graded_in_both_count_and_zeros_count(self):
        ref = [att("m1", "q1", 2), att("m1", "q2", 2, graded=False, status="failed", failure_reason="timeout"), att("m2", "q1", 4, policy="p")]
        cand = [att("m1", "q1", 0, policy="c"), att("m1", "q2", 4, policy="c"), att("m2", "q1", 4, policy="c")]
        c = compare(cand, ref, n_boot=0)
        self.assertEqual(c["pairs"], 2)
        self.assertEqual(c["candidate_only_graded"], 1)
        self.assertEqual((c["wins"], c["losses"], c["ties"]), (0, 1, 1))
        self.assertAlmostEqual(c["mean_delta"], -0.25)  # m1: -0.5, m2: 0, models weighted equally

    def test_coverage_counts_every_failure_reason(self):
        p = FakePolicy("p", failure_rates={"timeout": 0.2}, unreachable_models=("model-a",))
        attempts = make_attempts(SETUP, p)
        cov = evaluate(attempts, n_boot=0)["coverage"]
        n_per_model = len(SETUP.cases())
        self.assertEqual(cov["total"], 5 * n_per_model)
        self.assertEqual(cov["by_reason"]["unreachable"], n_per_model)
        self.assertEqual(cov["graded"] + sum(cov["by_reason"].values()), cov["total"])

    def test_balanced_mean_weights_models_equally(self):
        rows = [att("big", f"q{i}", 4) for i in range(10)] + [att("small", "q0", 0)]
        self.assertAlmostEqual(evaluate(rows, n_boot=0)["quality"]["balanced_mean"], 0.5)


class ReviewAndCost(unittest.TestCase):
    def test_review_flips_are_counted_both_ways(self):
        a = [att("m", "q1", 4, review=Review(True, True, 0.0)),
             att("m", "q2", 0, review=Review(True, True, 4.0)),
             att("m", "q3", 3, review=Review(True, False))]
        r = evaluate(a, n_boot=0)["review"]
        self.assertEqual((r["ran"], r["changed"], r["wrong_to_right"], r["right_to_wrong"]), (3, 2, 1, 1))

    def test_review_that_breaks_answers_is_visible(self):
        bad = make_attempts(SETUP, FakePolicy("bad", review_passes=1, review_break=0.5))
        r = evaluate(bad, n_boot=0)["review"]
        self.assertGreater(r["right_to_wrong"], r["wrong_to_right"])
        self.assertLess(r["mean_score_change"], 0)

    def test_cost_adds_up_per_stage(self):
        p = FakePolicy("p", tokens_per_stage={"prep": (100, 10), "draft": (1000, 100)}, review_passes=1)
        attempts = make_attempts(SETUP, p)
        cost = evaluate(attempts, n_boot=0)["cost"]
        n = len(attempts)
        self.assertEqual(cost["by_stage"]["draft"]["input_tokens"], 1000 * n)
        self.assertEqual(cost["by_stage"]["review"]["requests"], n)
        self.assertEqual(cost["total"]["requests"], 3 * n)

    def test_unknown_usage_is_not_counted_as_zero(self):
        from ai_scientist_eval.schema import StageUsage
        a = [att("m", "q1", 4, usage=[StageUsage("draft", 1, 100, 10, 2.0)]),
             att("m", "q2", 4, usage=[StageUsage("draft", None, None, 10, 2.0)])]
        cost = evaluate(a, n_boot=0)["cost"]
        self.assertEqual(cost["total"]["input_tokens"], 100)
        self.assertEqual(cost["total"]["unknown"]["input_tokens"], 1)
        self.assertEqual(cost["total"]["unknown"]["requests"], 1)
        self.assertIsNone(cost["per_graded_answer"]["input_tokens"])  # partly unknown: no average
        self.assertEqual(cost["per_graded_answer"]["output_tokens"], 10.0)

    def test_no_usage_at_all_is_unknown(self):
        cost = evaluate([att("m", "q1", 4)], n_boot=0)["cost"]
        self.assertEqual(cost["by_stage"], {})
        self.assertIsNone(cost["total"]["requests"])
        self.assertIsNone(cost["per_graded_answer"])


class FormatAndSafety(unittest.TestCase):
    def test_duplicate_comparison_identities_are_refused(self):
        dup = [att("m", "q1", 4, policy="c"), att("m", "q1", 0, policy="c")]
        ref = [att("m", "q1", 2)]
        with self.assertRaises(ValueError):
            compare(dup, ref, n_boot=0)
        with self.assertRaises(ValueError):
            compare(ref, dup, n_boot=0)
        with self.assertRaises(ValueError):
            evaluate(dup, n_boot=0)

    def test_negative_usage_is_refused(self):
        from ai_scientist_eval.schema import StageUsage
        with self.assertRaises(FormatError):
            att("m", "q", 1, usage=[StageUsage("draft", 1, -5, 0, 0.0)]).validate()

    def test_bad_records_are_refused(self):
        for bad in [dict(split="train"), dict(status="failed"), dict(graded=True, score=5, max_score=4),
                    dict(score=1.0), dict(status="failed", failure_reason="timeout", graded=True, score=1, max_score=4)]:
            with self.assertRaises(FormatError, msg=str(bad)):
                Attempt(case_id="q", task_family="f", split=bad.pop("split", "test"), model="m", policy_id="p", **bad).validate()

    def test_save_and_load_round_trip(self):
        attempts = make_attempts(SETUP, FakePolicy("p", review_passes=1, review_fix=0.5, failure_rates={"timeout": 0.1}))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.jsonl"
            save_attempts(path, attempts)
            self.assertEqual([a.to_dict() for a in load_attempts(path)], [a.to_dict() for a in attempts])
            self.assertNotIn("answer_text", path.read_text())

    def test_policy_id_ignores_the_label_and_tool_order(self):
        a = Policy("abc123", "c3-literal-v2", tools=("calc", "web"), name="one")
        b = Policy("abc123", "c3-literal-v2", tools=("web", "calc"), name="two")
        self.assertEqual(a.policy_id, b.policy_id)
        self.assertNotEqual(a.policy_id, Policy("abc123", "c3-branch", tools=("calc", "web")).policy_id)

    def test_leak_check_finds_held_out_questions_seen_by_the_optimizer(self):
        attempts = make_attempts(SETUP, FakePolicy("p"))
        held = sorted({a.case_id for a in attempts if a.split == "test"})
        searched = sorted({a.case_id for a in attempts if a.split == "search"})
        self.assertEqual(leak_check(searched, attempts), [])
        self.assertEqual(leak_check(searched + held[:2], attempts), held[:2])

    def test_mixed_policies_are_refused(self):
        with self.assertRaises(ValueError):
            evaluate([att("m", "q", 1, policy="a"), att("m", "q2", 1, policy="b")], n_boot=0)

    def test_bootstrap_is_deterministic(self):
        a, b = make_attempts(SETUP, FakePolicy("a")), make_attempts(SETUP, FakePolicy("b", effect=0.05))
        self.assertEqual(compare(b, a, n_boot=500, seed=3)["ci95"], compare(b, a, n_boot=500, seed=3)["ci95"])


if __name__ == "__main__":
    unittest.main()
