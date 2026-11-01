"""Frozen grading guides, local answer checks, and the offline toolkit bridge."""

from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import tempfile

from . import PipelineError
from .scoring import _toolkit
from .storage import fingerprint, read_json, require_private, write_json
from .strategies.question_types import TYPES


MANIFEST_FIELDS = {"rubric_item", "rubric_name", "max_points", "part_id", "problem_id",
                   "score_mode", "notes", "dependencies", "allowed_points", "score_step"}
METHODS = {"choice", "boolean", "set", "matching", "numeric", "judge"}


class ReferenceMismatch(PipelineError):
    """A substantive source failure must not be retried as a formatting mistake."""


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise PipelineError("Expected a finite grading number.")
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise PipelineError("Expected a finite grading number.") from None
    if not result.is_finite():
        raise PipelineError("Expected a finite grading number.")
    return result


def freeze_rubric(repo, directory, paper_id, draft, *, provided, pages, toolkit):
    """Validate an author response and publish an immutable toolkit-compatible guide."""
    directory = Path(directory)
    require_private(repo, [directory / "grading.json", directory / "exam_config.json", directory / "rubric_manifest.json"])
    if isinstance(draft, dict) and (draft.get("reference_matches") is False
            or (provided and draft.get("provided_rules_preserved") is False)):
        raise ReferenceMismatch("Reference mismatch or supplied grading rules could not be preserved.")
    if (not isinstance(draft, dict) or draft.get("reference_matches") is not True
            or (provided and draft.get("provided_rules_preserved") is not True)):
        raise PipelineError("The author could not confirm the reference or preserve supplied grading rules.")
    questions, criteria = draft.get("questions"), draft.get("criteria")
    if not isinstance(questions, list) or not questions or not isinstance(criteria, list) or not criteria:
        raise PipelineError("A grading guide needs questions and criteria.")
    ids = []
    for question in questions:
        if (not isinstance(question, dict) or set(question) != {"id", "type", "visual_dependency"}
                or not isinstance(question["id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.()-]*", question["id"])
                or question["type"] not in TYPES or type(question["visual_dependency"]) is not bool):
            raise PipelineError("Invalid question inventory in grading guide.")
        ids.append(question["id"])
    if len(set(value.casefold() for value in ids)) != len(ids):
        raise PipelineError("Duplicate question IDs in grading guide.")
    for item in criteria:
        if (not isinstance(item, dict) or item.get("question_id") not in ids
                or item.get("method") not in METHODS or not isinstance(item.get("rule"), str)
                or not item["rule"].strip() or not isinstance(item.get("source_pages"), list) or not item["source_pages"]):
            raise PipelineError("Invalid criterion or missing reference evidence.")
        for ref in item["source_pages"]:
            if (not isinstance(ref, dict) or set(ref) != {"role", "page"} or ref["role"] not in pages
                    or type(ref["page"]) is not int or not 1 <= ref["page"] <= pages[ref["role"]]):
                raise PipelineError("A grading reference points outside its source document.")
        if item["method"] != "judge" and "expected" not in item:
            raise PipelineError("Objective criteria require an expected answer.")
        _validate_key(item)
    if {item["question_id"] for item in criteria} != set(ids):
        raise PipelineError("Every question must retain its scoring denominator.")
    total = sum((number(item["max_points"]) for item in criteria), Decimal(0))
    frozen = {"schema_version": 1, "paper_id": paper_id,
              "rubric_source": "RUBRICS PROVIDED" if provided else "LLM GENERATED",
              "total_max_points": float(total), "questions": questions, "criteria": criteria}
    frozen["fingerprint"] = fingerprint(frozen)
    config = {"schema_version": 1, "exam_id": paper_id, "exam_title": paper_id,
              "approved_for_scoring": False,
              "paths": {"manifest": "rubric_manifest.json", "rubric": "References/rubric.pdf",
                        "prompt_template": "Prompts/template.txt", "prompt": "Prompts/prompt.txt",
                        "exams": "RawExams", "evals": "evals"},
              "filename_pattern": r"Exam(?P<id>[0-9]+)", "identity_mode": "numeric",
              "max_combined_pdf_bytes": 50000000,
              "rubric_validation": {"mode": "headings", "approved_sha256": ""},
              "notes": "Automatically validated; no human approval is implied."}
    manifest = {"exam_id": paper_id, "expected_total_max_points": float(total),
                "items": [{key: value for key, value in item.items() if key in MANIFEST_FIELDS} for item in criteria]}
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rubric-", dir=directory.parent) as temporary:
        work = Path(temporary)
        write_json(work / "exam_config.json", config)
        write_json(work / "rubric_manifest.json", manifest)
        _toolkit(toolkit, work / "exam_config.json")
        write_json(work / "grading.json", frozen)
        if directory.exists():
            if (read_json(directory / "grading.json") != frozen or read_json(directory / "exam_config.json") != config
                    or read_json(directory / "rubric_manifest.json") != manifest):
                raise PipelineError("Frozen grading rules changed; use a new pipeline run.")
        else:
            work.rename(directory)
    return frozen


def _validate_key(item):
    method = item["method"]
    if method == "judge":
        return
    allowed = {"exact", "proportional"} if method in {"set", "matching"} else {"exact"}
    if item["rule"] not in allowed:
        raise PipelineError("This objective policy needs a semantic judge; no rule is silently approximated.")
    expected = item["expected"]
    if method == "numeric":
        number(expected)
        if any(number(item.get(key, 0)) < 0 for key in ("absolute_tolerance", "relative_tolerance")):
            raise PipelineError("Numeric tolerances must be nonnegative.")
        scales = item.get("unit_scales", {})
        if (not isinstance(scales, dict) or any(not isinstance(key, str) or number(value) <= 0 for key, value in scales.items())
                or len({_token(key) for key in scales}) != len(scales)):
            raise PipelineError("Unit scales must be distinct and positive.")
    elif method == "boolean":
        if type(expected) is not bool:
            raise PipelineError("Boolean keys must be JSON true or false.")
    elif method == "set":
        if not isinstance(expected, list) or not expected or len({_token(x) for x in expected}) != len(expected):
            raise PipelineError("Set answer keys must be nonempty and distinct.")
    elif method == "matching":
        if (not isinstance(expected, dict) or not expected
                or len({_token(x) for x in expected}) != len(expected)):
            raise PipelineError("Matching keys must be nonempty and distinct.")
        for key, value in expected.items():
            if not _token(key) or not _token(value):
                raise PipelineError("Matching keys and values cannot be empty.")
    elif not isinstance(expected, str) or not expected.strip():
        raise PipelineError("Choice keys must be nonempty option tokens.")


def score_objective(guide, answers):
    """Return local grades plus criteria requiring a semantic judge."""
    grades, pending = [], []
    for item in guide["criteria"]:
        answer = answers.get(item["question_id"])
        grade = {key: item[key] for key in ("rubric_item", "rubric_name", "max_points")}
        if answer is not None and item["method"] == "judge" and (answer.get("answerable") is not False or answer.get("worked_solution", "").strip()):
            pending.append(item)
            continue
        elif answer is None or answer.get("answerable") is False:
            grade.update(awarded_points=0, explanation="No answer supplied for this question.")
        else:
            fraction = _fraction(item, answer)
            if fraction == 0 and item["method"] == "choice" and answer.get("worked_solution", "").strip():
                # A different label may still identify a printed option; never guess its mapping locally.
                pending.append(item)
                continue
            grade.update(awarded_points=float(number(item["max_points"]) * fraction),
                         explanation=f"Local {item['method']} check; credit fraction {fraction}.")
        grades.append(grade)
    return grades, pending


def _token(value):
    if not isinstance(value, (str, int, float, bool)):
        raise PipelineError("Expected a scalar answer token.")
    return str(value).strip().casefold()


def _fraction(item, answer):
    actual, expected, method = answer.get("final_answer"), item["expected"], item["method"]
    try:
        if method == "numeric":
            expected, actual = number(expected), number(actual)
            scales = item.get("unit_scales", {})
            if scales:
                unit = answer.get("unit", "").strip()
                scales = {key.strip(): number(value) for key, value in scales.items()}
                if unit not in scales:
                    return Decimal(0)
                actual *= scales[unit]
            tolerance = max(number(item.get("absolute_tolerance", 0)),
                            abs(expected) * number(item.get("relative_tolerance", 0)))
            return Decimal(int(abs(expected - actual) <= tolerance))
        if method == "set":
            if not isinstance(actual, list):
                return Decimal(0)
            a, e = {_token(x) for x in actual}, {_token(x) for x in expected}
            if len(a) != len(actual):
                return Decimal(0)
            correct, count = max(0, len(a & e) - len(a - e)), len(e)
            exact = a == e
        elif method == "matching":
            if not isinstance(actual, dict):
                return Decimal(0)
            a = {_token(k): _token(v) for k, v in actual.items()}
            e = {_token(k): _token(v) for k, v in expected.items()}
            correct = max(0, sum(a.get(k) == v for k, v in e.items()) - len(a.keys() - e.keys()))
            count, exact = len(e), a == e
        else:
            actual, expected = _token(actual), _token(expected)
            if method == "choice":
                for left, right in (("(", ")"), ("[", "]")):
                    if actual.startswith(left) and actual.endswith(right):
                        actual = actual[1:-1].strip()
                    if expected.startswith(left) and expected.endswith(right):
                        expected = expected[1:-1].strip()
            if method == "boolean" and actual not in {"true", "false"}:
                return Decimal(0)
            return Decimal(int(actual == expected))
        if item["rule"] == "proportional":
            return Decimal(correct) / Decimal(count)
        return Decimal(int(exact))
    except (PipelineError, TypeError, ValueError, ZeroDivisionError):
        return Decimal(0)
