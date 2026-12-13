"""Turn real matrix results into per-question attempts, read-only.

For each finished matrix run (e.g. final-c3-calc-web-rag-r1-paper13) it writes two
attempt files: the harness run and its frozen baseline (the matrix's parent run).
Numbers only: question ids, points, status, tokens. Answer and explanation text are
never read into the attempts.

Per question: points = sum of awarded points of that question's rubric criteria.
A model that was not graded on the paper gets one failed attempt per question with
its error mapped to a failure reason. The baseline's own error categories are not
in the matrix, so its ungraded models get the reason 'unknown'.

Each combination in a matrix is read from its own case run and gets its own policy id
and output file. Token counts the run did not record, and request counts (which the
matrix never records), are kept as unknown (None), not 0.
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


def _blank_to_none(value, cast):
    """'' or missing means the run did not record it: keep it unknown, never 0."""
    return None if value in (None, "") else cast(float(value))


def convert_matrix(results, matrix_dir, harness_label="c3-branch", baseline_label="baseline"):
    """One matrix run -> (harness attempts, baseline attempts, provenance).

    A matrix can hold several combinations (calc, web, rag, ...). Each has its own
    case run, so each is read from its own folder and gets its own policy id
    (harness_label when there is one combination, harness_label:combination when
    there are several). The baseline is written once per model and question.
    """
    results, matrix_dir = Path(results), Path(matrix_dir)
    config = json.loads((matrix_dir / "config.json").read_text())
    with open(matrix_dir / "matrix.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{matrix_dir.name}: matrix.csv has no rows")
    for field, what in (("paper_id", "paper"), ("parent", "baseline run")):
        values = {r[field] for r in rows}
        if len(values) != 1:
            raise ValueError(f"{matrix_dir.name}: expected one {what}, found {sorted(values)}; "
                             "question ids come from the folder name, so convert one paper per matrix")
    paper_no = matrix_dir.name.rsplit("paper", 1)[1]
    parent, paper_id, course = rows[0]["parent"], rows[0]["paper_id"], rows[0]["course"]

    by_case = defaultdict(list)
    for r in rows:
        by_case[r["case_run"]].append(r)
    combination = {case: case_rows[0].get("combination") or case for case, case_rows in by_case.items()}
    if len(set(combination.values())) != len(by_case):
        raise ValueError(f"{matrix_dir.name}: two case runs share one combination name")
    several = len(by_case) > 1

    base_paper = results / "pipelines" / parent / "papers" / paper_id
    base_grading = json.loads((base_paper / "rubric/grading.json").read_text())
    base_points = _points(base_paper / "criteria.csv")

    harness, case_prov, questions = [], [], None
    for case, case_rows in by_case.items():
        harness_paper = results / "pipelines" / case / "papers" / paper_id
        grading = json.loads((harness_paper / "rubric/grading.json").read_text())
        case_questions = _questions(grading)
        if questions is None:
            questions = case_questions
        elif case_questions != questions:
            raise ValueError(f"{matrix_dir.name}: case run {case} has a different question set")
        points = _points(harness_paper / "criteria.csv") if (harness_paper / "criteria.csv").exists() else {}
        policy_id = f"{harness_label}:{combination[case]}" if several else harness_label
        seen = set()
        for r in case_rows:
            model = r["model_key"]
            if model in seen:
                raise ValueError(f"{matrix_dir.name}: model {model} appears twice in case run {case}")
            seen.add(model)
            harness += _model_attempts(paper_no, course, model, policy_id, questions,
                                       points.get(model) if r["grading_status"] == "graded" else None,
                                       failure_reason(r["error_category"]), r)
        case_prov.append({"case_run": case, "combination": combination[case], "policy_id": policy_id,
                          "rubric_fingerprint": grading.get("fingerprint"),
                          "rubric_match": grading.get("fingerprint") == base_grading.get("fingerprint")})

    base, base_status = [], {}
    for r in rows:
        status = r["baseline_grading_status"]
        if base_status.setdefault(r["model_key"], status) != status:
            raise ValueError(f"{matrix_dir.name}: model {r['model_key']} has two different baseline statuses")
    for model, status in base_status.items():
        base += _model_attempts(paper_no, course, model, baseline_label, questions,
                                base_points.get(model) if status == "graded" else None, "unknown", None)

    provenance = {
        "paper": paper_no, "paper_id": paper_id, "course": course, "matrix_run": matrix_dir.name,
        "harness_code_version": _hash(config["code"]), "baseline_run": parent,
        "rubric_fingerprint": case_prov[0]["rubric_fingerprint"],
        "baseline_rubric_fingerprint": base_grading.get("fingerprint"),
        "rubric_match": all(c["rubric_match"] for c in case_prov),
        "questions": len(questions), "case_runs": case_prov,
    }
    return harness, base, provenance


def _model_attempts(paper_no, course, model, policy_id, questions, points, reason, row):
    out = []
    usage = None
    if row is not None:
        # matrix.csv has no request count, so requests stay unknown (None), not 0
        usage = StageUsage("draft", None, _blank_to_none(row.get("prompt_tokens"), int),
                           _blank_to_none(row.get("completion_tokens"), int),
                           _blank_to_none(row.get("elapsed_seconds"), float))
    for i, (qid, (items, max_points)) in enumerate(questions.items()):
        a = Attempt(case_id=f"p{paper_no}:{qid}", task_family=course, split="test", model=model, policy_id=policy_id)
        if usage and i == 0:  # whole-paper usage is booked once, on the first question
            a.usage = [usage]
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
    all_h, all_b, prov, skipped = defaultdict(list), [], [], []
    for matrix_dir in sorted((results / "matrices").glob(args.pattern)):
        # the runner writes status.json and matrix.csv when a matrix run has finished
        if not ((matrix_dir / "matrix.csv").exists() and (matrix_dir / "status.json").exists()):
            print("skip (not finished):", matrix_dir.name)
            continue
        try:
            h, b, p = convert_matrix(results, matrix_dir)
        except (ValueError, OSError, KeyError, IndexError) as error:
            # one odd matrix must not stop the others; it is reported and left out
            print(f"skip (cannot convert): {matrix_dir.name}: {error}")
            skipped.append(matrix_dir.name)
            continue
        for a in h:
            all_h[a.policy_id].append(a)
        all_b += b
        prov.append(p)
        print(f"paper {p['paper']}: {p['questions']} questions, {len(p['case_runs'])} case run(s), rubric match {p['rubric_match']}")
    for policy_id, attempts in sorted(all_h.items()):
        save_attempts(out / f"{policy_id.replace(':', '__').replace('+', '-')}.jsonl", attempts)
    save_attempts(out / "baseline.jsonl", all_b)
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    if skipped:
        print(f"left out {len(skipped)} matrix run(s) that could not be converted: {', '.join(skipped)}")
    print(f"wrote {sum(map(len, all_h.values()))} harness attempts in {len(all_h)} file(s) + {len(all_b)} baseline attempts to {out}")


if __name__ == "__main__":
    main()
