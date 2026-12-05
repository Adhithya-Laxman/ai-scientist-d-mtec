"""Matched model-level grade statistics shared by execution and reporting."""
import random
import statistics

def paired_summary(condition, baseline, scores, models):
    """Bootstrap model pairs, preserving the same baseline in every resample."""
    models = sorted(models)
    delta = [scores[m] - baseline[m] for m in models]
    result = {"condition": condition, "n": len(delta), "baseline_mean": None,
              "score_mean": None, "delta_mean": None, "delta_median": None,
              "wins": 0, "ties": 0, "losses": 0, "ci_low": None, "ci_high": None}
    if not delta:
        return result
    result.update(baseline_mean=statistics.mean(baseline[m] for m in models),
                  score_mean=statistics.mean(scores[m] for m in models),
                  delta_mean=statistics.mean(delta), delta_median=statistics.median(delta),
                  wins=sum(x > 1e-8 for x in delta), ties=sum(abs(x) <= 1e-8 for x in delta),
                  losses=sum(x < -1e-8 for x in delta))
    if len(delta) > 1:
        rng = random.Random(20261105)
        means = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(5000))
        result.update(ci_low=means[125], ci_high=means[4874])
    return result
