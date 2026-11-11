"""Grades-only, offline comparison of one frozen paper and its recovered harnesses."""

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics

from ai_scientist.external_reference import _match
from ai_scientist.models.registry import get_model
from ai_scientist.storage import file_hash, fingerprint, require_private


CONDITIONS = [
    {"key": "baseline", "label": "Baseline", "kind": "baseline"},
    {"key": "calc+web+rag", "label": "Calculator + Web + RAG", "kind": "harness"},
    {"key": "calc", "label": "Calculator", "kind": "harness"},
    {"key": "web", "label": "Web", "kind": "harness"},
    {"key": "rag", "label": "RAG", "kind": "harness"},
]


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


def analyze(records, conditions=CONDITIONS):
    tables = {c["key"]: {} for c in conditions}
    seen = set()
    for row in records:
        key = row["condition"], row["model_key"]
        if key in seen or key[0] not in tables:
            raise ValueError("Duplicate or unknown model/condition grade")
        seen.add(key)
        if row["grading_status"] == "graded":
            value = row["score"]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("Invalid graded score")
            tables[key[0]][key[1]] = value
    available = [c for c in conditions if c.get("available", True)]
    common = set.intersection(*(set(tables[c["key"]]) for c in available))
    baseline = tables["baseline"]
    return {"pairwise": [paired_summary(c["key"], baseline, tables[c["key"]],
                                      set(baseline) & set(tables[c["key"]]))
                         for c in available if c["kind"] != "baseline"],
            "common": [paired_summary(c["key"], baseline, tables[c["key"]], common)
                       for c in available if c["kind"] != "baseline"]}, sorted(common)


def build(repo, paper=1):
    """Read only explicit grade CSVs and numeric recovery/public-reference metadata."""
    repo = Path(repo)
    if paper not in (1, 3):
        raise ValueError("Only the authorized Paper 1 and Paper 3 comparisons are supported")
    conditions = [dict(c) for c in CONDITIONS]
    baseline = "qpaper-001" if paper == 1 else "batch-six-001-retry-001"
    runs = {"baseline": baseline, **{c["key"]: f"format-recovery-20261105-001-paper{paper}-" +
            c["key"].replace("+", "-") for c in CONDITIONS[1:]}}
    target, snapshot, matrix_hashes = None, None, {}
    question_count = 20
    if paper == 3:
        # Derive the identity from the explicitly authorized recovered grades, not an inventory.
        with (repo / "results/pipelines" / runs["calc"] / "scores.csv").open(newline="") as stream:
            ids = {r["paper_id"] for r in csv.DictReader(stream)}
        if len(ids) != 1:
            raise ValueError("Recovered grades must identify exactly one paper")
        target = next(iter(ids))
        matrix = repo / "results/matrices/next-five-quota-fixed-20261105-001-paper3"
        snapshot = json.loads((matrix / "snapshot.json").read_text())
        api = json.loads((matrix / "api-phase.json").read_text())
        if snapshot.get("container_status") != "exited" or not api.get("complete"):
            raise ValueError("Paper 3 must be terminal with all API and local report work finished")
        jobs = json.loads((matrix / "status.json").read_text())["jobs"]
        if len(jobs) != 1:
            raise ValueError("Expected exactly one final combined condition")
        job = jobs[0]
        if (job.get("paper_id") != target or job.get("combination") != "calc+web+rag"
                or job.get("effective_combination") != "calc+web"
                or job.get("rag_status") != "unavailable" or job.get("status") not in ("partial", "complete")):
            raise ValueError("Final combined fallback provenance differs")
        runs["calc+web+rag"] = job["run_id"]
        del runs["rag"]
        question_count = snapshot["questions_per_paper_assumption"]
        if question_count != 15:
            raise ValueError("Paper 3 observed question count differs")
        conditions[1].update(label="Calculator + Web (RAG unavailable)", effective_toolset="calc+web", rag_status="unavailable")
        conditions[-1].update(available=False, availability_reason="No eligible course context", rag_status="unavailable")
        matrix_hashes = {name: file_hash(matrix / name) for name in ("snapshot.json", "status.json", "api-phase.json")}
    records, recovery, checksums = [], [], {}
    identity, cohort, maximum, judge, rubric_hash = None, None, None, None, None
    for condition, run in runs.items():
        folder = repo / "results/pipelines" / run
        config = json.loads((folder / "config.json").read_text())
        if judge is None:
            judge = config["judge"]
        if config["judge"] != judge or condition != "baseline" and config["from_run"] != baseline:
            raise ValueError("Baseline/judge provenance differs")
        path = folder / "scores.csv"
        checksums[condition] = file_hash(path)
        with path.open(newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if target is None or r["paper_id"] == target]
        ids = {x["paper_id"] for x in rows}
        models = {x["model_key"] for x in rows}
        maxima = {float(x["max_points"]) for x in rows}
        if identity is None:
            identity, cohort, maximum = ids, models, maxima
        if len(ids) != 1 or ids != identity or models != cohort or maxima != maximum or len(maxima) != 1:
            raise ValueError("Paper, cohort or mark scale differs")
        current_rubric = file_hash(folder / "papers" / next(iter(ids)) / "rubric/grading.json")
        if rubric_hash is None:
            rubric_hash = current_rubric
        if current_rubric != rubric_hash:
            raise ValueError("Frozen grading guide differs")
        for row in rows:
            graded = row["grading_status"] == "graded"
            score = float(row["score_percent"]) if graded else None
            if graded and not math.isclose(score, 100 * float(row["awarded_points"]) / float(row["max_points"]), abs_tol=1e-6):
                raise ValueError("Grade totals disagree")
            records.append({"model_key": row["model_key"], "condition": condition,
                            "score": score, "grading_status": row["grading_status"],
                            "solver_status": row["solver_status"],
                            "visual_information_omitted": row["visual_information_omitted"].lower() == "true"})
        if condition != "baseline":
            expected = len(cohort) * question_count
            if paper == 3 and condition == "calc+web+rag":
                if snapshot["model_count"] != len(cohort) or snapshot["completed_question_units"] != expected:
                    raise ValueError("Final combined unit coverage differs")
                graded = sum(r["grading_status"] == "graded" for r in rows)
                if snapshot["graded_model_conditions"] != graded:
                    raise ValueError("Final combined grade coverage differs")
                stats = {"graded": graded, "ungraded": len(cohort) - graded, "repaired_units": None,
                         "missing_units": expected - snapshot["answered_question_units"]}
            else:
                summary = json.loads((folder / "format-recovery-summary.json").read_text())["papers"]
                if len(summary) != 1:
                    raise ValueError("Recovery must contain exactly one paper")
                stats = summary[0]
            recovery.append({"condition": condition, **{k: stats[k] for k in
                             ["graded", "ungraded", "repaired_units", "missing_units"]},
                             "expected_units": expected, "usable_units": expected - stats["missing_units"]})
    if paper == 3:
        records.extend({"model_key": m, "condition": "rag", "score": None, "grading_status": "unavailable",
                        "solver_status": "rag_unavailable", "visual_information_omitted": False} for m in cohort)
    summaries, common = analyze(records, conditions)
    reference_path = repo / "results/pipelines" / baseline / "artificial_analysis.json"
    reference = json.loads(reference_path.read_text())
    digest = reference.pop("fingerprint")
    if fingerprint(reference) != digest:
        raise ValueError("Public reference snapshot integrity check failed")
    reference = {"source": "https://artificialanalysis.ai/", "status": reference["status"],
                 "retrieved_at": reference["retrieved_at"],
                 "models": {m: _match(m, reference.get("raw", {}).get("data", [])) for m in sorted(cohort)}}
    return {"generated_at": datetime.now(timezone.utc).isoformat(), "paper_label": f"Paper {paper}",
            "models": sorted(cohort), "model_labels": {m: get_model(m).MODEL.model_id.rsplit("/", 1)[-1] for m in cohort},
            "conditions": conditions, "records": records, "summaries": summaries,
            "availability_note": ("Paper 3 has no eligible RAG context. The requested combined condition used calculator + web; pure RAG is unavailable and excluded from matched comparisons. Missing grades are not zero." if paper == 3 else ""),
            "common_models": common, "recovery": recovery, "reference": reference,
            "provenance": {"baseline_run": baseline, "harness_runs": runs, "grade_csv_sha256": checksums,
                           "public_reference_sha256": file_hash(reference_path),
                           "frozen_grading_sha256": rubric_hash,
                           "score_scale": "0–100 percent; deltas are percentage points",
                           "question_count": question_count, "max_points": next(iter(maximum)),
                           "terminal_matrix_sha256": matrix_hashes,
                           "inference": "Descriptive result for one paper and one run per model/condition; model-pair bootstrap is not cross-paper evidence."}}


def publish(repo, destination, paper=1):
    destination = Path(destination)
    require_private(Path(repo), [destination / "index.html", destination / "summary.json"])
    destination.mkdir(parents=True, exist_ok=True)
    data = build(repo, paper=paper)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("paper_dashboard.html").read_text()
    if template.count("__DATA__") != 1:
        raise ValueError("Dashboard template must contain one data slot")
    (destination / "summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    (destination / "index.html").write_text(template.replace("__DATA__", payload))
    return data
