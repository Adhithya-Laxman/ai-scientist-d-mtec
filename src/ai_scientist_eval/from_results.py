"""Turn real matrix results into per-question attempts, read-only.

For each finished matrix run (e.g. final-c3-calc-web-rag-r1-paper13) it writes two
attempt files: the harness run and its frozen baseline (the matrix's parent run).
Numbers only: question ids, points, status, tokens. Answer and explanation text are
never read into the attempts.

Per question: points = sum of awarded points of that question's rubric criteria.
A model that was not graded on the paper gets one failed attempt per question with
its error mapped to a failure reason. The baseline's own error categories are not
in the matrix, so its ungraded models get the reason 'unknown'.
"""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .schema import Attempt, StageUsage, save_attempts


def failure_reason(error_category):
    e = (error_category or "").lower()
    if e.startswith("tokenize"):
        return "unreachable"
    if e in ("invalid_harness_answer", "invalid_answer"):
        return "rejected_format"
    if e in ("incomplete_answer",):
        return "incomplete"
    if "timeout" in e or e in ("http_504", "http_499", "transport_error"):
        return "timeout"
    if e.startswith("http_") or e:
        return "server_error"
    return "unknown"


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def _questions(grading):
    """question id -> (list of rubric items, max points), in rubric order."""
    items, maxes = defaultdict(list), defaultdict(float)
    for c in grading["criteria"]:
        items[c["question_id"]].append(c["rubric_item"])
        maxes[c["question_id"]] += float(c["max_points"])
    return {q["id"]: (items[q["id"]], maxes[q["id"]]) for q in grading["questions"] if q["id"] in items}


def _points(criteria_csv):
    """model -> rubric item -> awarded points (numbers only)."""
    out = defaultdict(dict)
    with open(criteria_csv, newline="") as f:
        for r in csv.DictReader(f):
            out[r["model_key"]][r["rubric_item"]] = float(r["awarded_points"] or 0)
    return out


def convert_matrix(results, matrix_dir, harness_label="c3-branch", baseline_label="baseline"):
    results, matrix_dir = Path(results), Path(matrix_dir)
    config = json.loads((matrix_dir / "config.json").read_text())
    rows = list(csv.DictReader(open(matrix_dir / "matrix.csv", newline="")))
    paper_no = matrix_dir.name.rsplit("paper", 1)[1]
    parent = rows[0]["parent"]
    paper_id = rows[0]["paper_id"]
    course = rows[0]["course"]
    harness_paper = results / "pipelines" / rows[0]["case_run"] / "papers" / paper_id
    base_paper = results / "pipelines" / parent / "papers" / paper_id
    grading = json.loads((harness_paper / "rubric/grading.json").read_text())
    base_grading = json.loads((base_paper / "rubric/grading.json").read_text())
    questions = _questions(grading)
    provenance = {
        "paper": paper_no, "paper_id": paper_id, "course": course, "matrix_run": matrix_dir.name,
        "harness_code_version": _hash(config["code"]), "baseline_run": parent,
        "rubric_fingerprint": grading.get("fingerprint"), "baseline_rubric_fingerprint": base_grading.get("fingerprint"),
        "rubric_match": grading.get("fingerprint") == base_grading.get("fingerprint"),
        "questions": len(questions),
    }
    harness_points = _points(harness_paper / "criteria.csv") if (harness_paper / "criteria.csv").exists() else {}
    base_points = _points(base_paper / "criteria.csv")
    harness, base = [], []
    for r in rows:
        model = r["model_key"]
        harness += _model_attempts(paper_no, course, model, f"{harness_label}", questions,
                                   harness_points.get(model) if r["grading_status"] == "graded" else None,
                                   failure_reason(r["error_category"]), r)
        base_graded = r["baseline_grading_status"] == "graded"
        base += _model_attempts(paper_no, course, model, baseline_label, questions,
                                base_points.get(model) if base_graded else None, "unknown", None)
    return harness, base, provenance


def _model_attempts(paper_no, course, model, policy_id, questions, points, reason, row):
    out = []
    usage = None
    if row is not None:
        usage = (int(float(row["prompt_tokens"] or 0)), int(float(row["completion_tokens"] or 0)), float(row["elapsed_seconds"] or 0))
    for i, (qid, (items, max_points)) in enumerate(questions.items()):
        a = Attempt(case_id=f"p{paper_no}:{qid}", task_family=course, split="test", model=model, policy_id=policy_id)
        if usage and i == 0:  # whole-paper usage is booked once, on the first question
            a.usage = [StageUsage("draft", 0, usage[0], usage[1], usage[2])]
        if points is None or not all(item in points for item in items):
            a.status, a.failure_reason = "failed", reason if points is None else "unknown"
        else:
            a.graded, a.score, a.max_score = True, sum(points[item] for item in items), max_points
            a.score = min(a.score, a.max_score)
        out.append(a.validate())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", help="the repo's results/ folder")
    ap.add_argument("out_dir")
    ap.add_argument("--pattern", default="final-c3-calc-web-rag-r1-paper*")
    args = ap.parse_args(argv)
    results, out = Path(args.results), Path(args.out_dir)
    all_h, all_b, prov = [], [], []
    for matrix_dir in sorted((results / "matrices").glob(args.pattern)):
        # the runner writes status.json and matrix.csv when a matrix run has finished
        if not ((matrix_dir / "matrix.csv").exists() and (matrix_dir / "status.json").exists()):
            print("skip (not finished):", matrix_dir.name)
            continue
        h, b, p = convert_matrix(results, matrix_dir)
        all_h += h
        all_b += b
        prov.append(p)
        print(f"paper {p['paper']}: {p['questions']} questions, rubric match {p['rubric_match']}")
    save_attempts(out / "c3-branch.jsonl", all_h)
    save_attempts(out / "baseline.jsonl", all_b)
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"wrote {len(all_h)} + {len(all_b)} attempts to {out}")


if __name__ == "__main__":
    main()
