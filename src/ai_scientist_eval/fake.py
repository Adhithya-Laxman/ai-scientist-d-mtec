"""Invented attempts for developing and testing the evaluator. No model calls, no exam data.

The same (model, question) always has the same underlying difficulty, whatever the
policy, so two policies can be compared on matched pairs. Each policy adds its own
known effect, failures, review behaviour and cost, so tests can check that the
evaluator finds what was put in.
"""
from dataclasses import dataclass, field
import hashlib
import random

from .schema import SPLITS, Attempt, Check, Review, StageUsage


def _rng(*parts):
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


@dataclass
class FakeSetup:
    """The world: models, task families and questions. Shared by all policies."""
    models: dict = field(default_factory=lambda: {"model-a": 0.35, "model-b": 0.5, "model-c": 0.65, "model-d": 0.45, "model-e": 0.55})
    families: tuple = ("arithmetic", "definitions", "graph-reading", "multi-step")
    questions_per_family: dict = field(default_factory=lambda: {"search": 6, "validation": 3, "test": 3})
    max_score: float = 4.0
    seed: int = 0

    def cases(self):
        out = []
        for family in self.families:
            for split in SPLITS:
                for i in range(self.questions_per_family[split]):
                    out.append((f"{family}-{split}-{i:02d}", family, split))
        return out

    def base(self, model, case_id):
        """Expected normalized score of this model on this question before any policy effect."""
        difficulty = _rng(self.seed, "difficulty", case_id).gauss(0, 0.15)
        return self.models[model] + difficulty


@dataclass
class FakePolicy:
    """What a policy does in the fake world. All effects are on the 0-1 score scale."""
    policy_id: str
    effect: float = 0.0
    family_effect: dict = field(default_factory=dict)
    search_bonus: float = 0.0          # extra gain on the search split only: simulates overfitting
    noise: float = 0.05
    failure_rates: dict = field(default_factory=dict)   # reason -> probability per attempt
    unreachable_models: tuple = ()
    review_passes: int = 0
    review_fix: float = 0.0            # chance the review repairs a below-threshold answer
    review_break: float = 0.0          # chance the review spoils an answer at/above threshold
    tokens_per_stage: dict = field(default_factory=lambda: {"draft": (3000, 600)})
    seconds_per_request: float = 20.0


def make_attempts(setup, policy, *, seeds=(0,), threshold=0.5):
    attempts = []
    for model in setup.models:
        for case_id, family, split in setup.cases():
            for seed in seeds:
                attempts.append(_attempt(setup, policy, model, case_id, family, split, seed, threshold))
    return attempts


def _attempt(setup, p, model, case_id, family, split, seed, threshold):
    r = _rng(setup.seed, p.policy_id, model, case_id, seed)
    a = Attempt(case_id=case_id, task_family=family, split=split, model=model, policy_id=p.policy_id, seed=seed)
    a.usage = [StageUsage(stage, 1, inp, out, p.seconds_per_request) for stage, (inp, out) in p.tokens_per_stage.items()]
    if model in p.unreachable_models:
        a.status, a.failure_reason, a.usage = "failed", "unreachable", []
        return a
    for reason, rate in sorted(p.failure_rates.items()):
        if r.random() < rate:
            a.status, a.failure_reason = "failed", reason
            return a
    value = setup.base(model, case_id) + p.effect + p.family_effect.get(family, 0.0)
    value += p.search_bonus if split == "search" else 0.0
    value += r.gauss(0, p.noise)
    before = _points(value, setup.max_score)
    after = before
    if p.review_passes:
        a.usage.append(StageUsage("review", 1, 3500, 400, p.seconds_per_request))
        a.review = Review(ran=True, changed_answer=False)
        if before / setup.max_score < threshold and r.random() < p.review_fix:
            after = setup.max_score * max(threshold, min(1.0, before / setup.max_score + 0.5))
        elif before / setup.max_score >= threshold and r.random() < p.review_break:
            after = 0.0
        if after != before:
            a.review = Review(ran=True, changed_answer=True, score_before_review=before)
    a.answer_ref = f"private/{p.policy_id}/{model}/{case_id}-{seed}.json"
    a.graded, a.score, a.max_score = True, after, setup.max_score
    a.checks = [Check("format", True)]
    return a.validate()


def _points(value, max_score):
    """Round to half points inside 0..max_score. Zeros are real graded zeros."""
    return min(max_score, max(0.0, round(value * max_score * 2) / 2))
