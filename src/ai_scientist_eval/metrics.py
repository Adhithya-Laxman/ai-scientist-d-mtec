"""evaluate(attempts, reference=None) -> Metrics.

Scores are per question, between 0 and 1. Averages are balanced: questions within a
task family, families equally within a model, then models equally (the same idea as
benchmark_dashboard.py with courses). Comparisons use only matched pairs: same model,
question and seed, graded in both policies. Graded zeros count. Ungraded attempts
are left out of scores and counted in coverage.
"""
from collections import Counter, defaultdict
import random
import statistics as st

from .schema import FAILURE_REASONS, SPLITS, STAGES, USAGE_FIELDS


class EvaluationError(ValueError):
    pass


def _one_policy(attempts):
    ids = {a.policy_id for a in attempts}
    if len(ids) != 1:
        raise EvaluationError(f"expected one policy, got {sorted(ids)}")
    return ids.pop()


def _unique(attempts, side):
    """Two attempts with the same (model, question, seed) would be counted twice."""
    counts = Counter(a.key() for a in attempts)
    dupes = sorted((k for k, n in counts.items() if n > 1), key=str)
    if dupes:
        raise EvaluationError(f"{side} has {len(dupes)} duplicate (model, question, seed) keys, e.g. {dupes[0]}")


def balanced_mean(rows):
    """rows: (model, family, value). Mean within family, families equal per model, models equal."""
    by = defaultdict(lambda: defaultdict(list))
    for model, family, value in rows:
        by[model][family].append(value)
    if not by:
        return None
    return st.mean(st.mean(st.mean(v) for v in fam.values()) for fam in by.values())


def coverage(attempts):
    total = len(attempts)
    graded = sum(a.graded for a in attempts)
    reasons = Counter(a.failure_reason for a in attempts if a.status != "answered")
    answered_ungraded = sum(a.status == "answered" and not a.graded for a in attempts)
    return {
        "total": total, "graded": graded, "rate": round(graded / total, 4) if total else None,
        "by_reason": {r: reasons.get(r, 0) for r in FAILURE_REASONS if reasons.get(r)},
        "answered_but_ungraded": answered_ungraded,
        "skipped": sum(a.status == "skipped" for a in attempts),
    }


def quality(attempts):
    graded = [a for a in attempts if a.graded]
    return {
        "balanced_mean": _round(balanced_mean((a.model, a.task_family, a.normalized) for a in graded)),
        "plain_mean": _round(st.mean(a.normalized for a in graded)) if graded else None,
        "zeros": sum(a.score == 0 for a in graded),
        "n_graded": len(graded),
        "models": len({a.model for a in graded}),
        "questions": len({a.case_id for a in graded}),
    }


def cost(attempts):
    """Sums of the usage that was recorded. Unknown (None) values are counted, never
    added as 0. A total is None when nothing of that kind was recorded; a per-answer
    figure is given only when the value is known for every usage record."""
    def empty():
        return {"records": 0, **{k: 0 for k in USAGE_FIELDS}, "unknown": {k: 0 for k in USAGE_FIELDS}}
    stages = {s: empty() for s in STAGES}
    for a in attempts:
        for u in a.usage:
            s = stages[u.stage]
            s["records"] += 1
            for k in USAGE_FIELDS:
                value = getattr(u, k)
                if value is None:
                    s["unknown"][k] += 1
                else:
                    s[k] += value

    def finish(s):
        out = dict(s)
        for k in USAGE_FIELDS:
            if s["records"] == 0 or s["unknown"][k] == s["records"]:
                out[k] = None  # nothing recorded: unknown, not 0
        return out

    total = empty()
    for s in stages.values():
        total["records"] += s["records"]
        for k in USAGE_FIELDS:
            total[k] += s[k]
            total["unknown"][k] += s["unknown"][k]
    total = finish(total)
    graded = sum(a.graded for a in attempts)
    per_graded = None
    if graded and total["records"]:
        per_graded = {k: (_round(total[k] / graded, 1) if total[k] is not None and not total["unknown"][k] else None)
                      for k in USAGE_FIELDS}
    return {
        "by_stage": {k: finish(v) for k, v in stages.items() if v["records"]},
        "total": total,
        "per_graded_answer": per_graded,
        "one_time_prep": finish(stages["prep"]),
    }


def review_effect(attempts, threshold=0.5):
    """Counts of answers the review pass changed, judged right/wrong at the threshold."""
    ran = [a for a in attempts if a.review.ran]
    out = {"ran": len(ran), "changed": 0, "wrong_to_right": 0, "right_to_wrong": 0, "other_changes": 0, "mean_score_change": None}
    deltas = []
    for a in ran:
        if not (a.review.changed_answer and a.graded):
            continue
        out["changed"] += 1
        before, after = a.review.score_before_review / a.max_score, a.normalized
        deltas.append(after - before)
        if before < threshold <= after:
            out["wrong_to_right"] += 1
        elif after < threshold <= before:
            out["right_to_wrong"] += 1
        else:
            out["other_changes"] += 1
    out["mean_score_change"] = _round(st.mean(deltas)) if deltas else None
    return out


def by_split(attempts):
    out = {}
    for split in SPLITS:
        rows = [(a.model, a.task_family, a.normalized) for a in attempts if a.graded and a.split == split]
        out[split] = {"balanced_mean": _round(balanced_mean(rows)), "n_graded": len(rows)}
    s, t = out["search"]["balanced_mean"], out["test"]["balanced_mean"]
    out["search_minus_test"] = _round(s - t) if s is not None and t is not None else None
    return out


def matched_pairs(candidate, reference):
    ref = {a.key(): a for a in reference if a.graded}
    pairs = [(a, ref[a.key()]) for a in candidate if a.graded and a.key() in ref]
    return pairs


def compare(candidate, reference, *, n_boot=5000, seed=0, resample="model", tie=1e-9, splits=None):
    """Candidate minus reference on matched pairs, with a bootstrap 95% interval."""
    if splits:
        candidate = [a for a in candidate if a.split in splits]
        reference = [a for a in reference if a.split in splits]
    _unique(candidate, "candidate")
    _unique(reference, "reference")
    pairs = matched_pairs(candidate, reference)
    out = {
        "candidate": _one_policy(candidate), "reference": _one_policy(reference),
        "pairs": len(pairs), "models": len({c.model for c, _ in pairs}), "questions": len({c.case_id for c, _ in pairs}),
        "candidate_only_graded": sum(a.graded for a in candidate) - len(pairs),
        "reference_only_graded": sum(a.graded for a in reference) - len(pairs),
    }
    if not pairs:
        return {**out, "mean_delta": None, "ci95": None, "wins": 0, "losses": 0, "ties": 0, "by_family": {}}
    rows = [(c.model, c.task_family, c.normalized - r.normalized) for c, r in pairs]
    deltas = [d for _, _, d in rows]
    out["mean_delta"] = _round(balanced_mean(rows))
    out["ci95"] = _bootstrap(rows, n_boot, seed, resample)
    out["wins"] = sum(d > tie for d in deltas)
    out["losses"] = sum(d < -tie for d in deltas)
    out["ties"] = len(deltas) - out["wins"] - out["losses"]
    fam = defaultdict(list)
    for m, f, d in rows:
        fam[f].append((m, f, d))
    out["by_family"] = {f: {"mean_delta": _round(balanced_mean(r)), "pairs": len(r)} for f, r in sorted(fam.items())}
    per_model = defaultdict(list)
    for m, f, d in rows:
        per_model[m].append((m, f, d))
    out["by_model"] = {m: {"mean_delta": _round(balanced_mean(r)), "pairs": len(r)} for m, r in sorted(per_model.items())}
    return out


def _bootstrap(rows, n_boot, seed, resample):
    """Resample models (default) or questions with replacement; deterministic for a seed."""
    if n_boot <= 0:
        return None
    if resample == "model":
        groups = defaultdict(list)
        for row in rows:
            groups[row[0]].append(row)
    elif resample == "question":
        groups = {i: [row] for i, row in enumerate(rows)}
    else:
        raise EvaluationError(f"resample must be 'model' or 'question', got {resample!r}")
    keys = sorted(groups, key=str)
    if len(keys) < 2:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = []
        for j, k in enumerate(rng.choices(keys, k=len(keys))):
            # relabel resampled models so a model drawn twice counts twice
            sample += [(f"{r[0]}#{j}", r[1], r[2]) for r in groups[k]] if resample == "model" else groups[k]
        stats.append(balanced_mean(sample))
    stats.sort()
    return [_round(stats[int(0.025 * (n_boot - 1))]), _round(stats[int(0.975 * (n_boot - 1))])]


def leak_check(search_case_ids, attempts):
    """Validation/test questions that the optimizer saw. Must be empty."""
    held = {a.case_id for a in attempts if a.split in ("validation", "test")}
    return sorted(held & set(search_case_ids))


def evaluate(attempts, reference=None, *, threshold=0.5, n_boot=5000, seed=0, resample="model"):
    _unique(attempts, "attempts")
    out = {
        "policy_id": _one_policy(attempts),
        "coverage": coverage(attempts),
        "quality": quality(attempts),
        "by_split": by_split(attempts),
        "cost": cost(attempts),
        "review": review_effect(attempts, threshold),
    }
    if reference is not None:
        out["comparison"] = compare(attempts, reference, n_boot=n_boot, seed=seed, resample=resample)
        out["comparison_test_split"] = compare(attempts, reference, n_boot=n_boot, seed=seed, resample=resample, splits=("test",))
    return out


def _round(x, digits=4):
    return None if x is None else round(x, digits)
