"""Deterministic checks of one structured answer: coverage, format, calculations, citations.

No model calls and no grading material: only the candidate answer, the question's
own text and the sources the tools returned. An ``Issue`` message goes back to the
solver for revision. Traces store only check and code, so they carry no paper text.
"""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
import re

from .calculator import CalculatorError, evaluate
from .tools import source_problem

MAX_EQUATIONS = 200
RELATIVE_TOLERANCE = 0.001


@dataclass(frozen=True)
class Issue:
    check: str  # coverage | format | calculations | citations
    code: str
    message: str
    blocking: bool = True  # non-blocking issues are recorded but do not trigger a revision

    def record(self):
        return {"check": self.check, "code": self.code, "blocking": self.blocking}


# ---------------------------------------------------------------- deterministic repair

_NUMBER = r"[-+]?(?:\d{1,3}(?:[,' ]\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
_NUMERIC_WITH_UNIT = re.compile(rf"^\s*(?P<prefix>[$€£]|CHF\s*|USD\s*|EUR\s*)?(?P<value>{_NUMBER})\s*(?P<suffix>%|[A-Za-z$€£/][\w/$€£ ]*)?\s*$")


def _plain_number(text):
    return re.sub(r"[,' ]", "", text)


def repair(answer, qtype):
    """Fix representation slips without touching the meaning; returns (answer, repairs)."""
    answer, repairs, value = dict(answer), [], answer.get("final_answer")
    if qtype == "true_false" and isinstance(value, str) and value.strip().casefold() in {"true", "false"}:
        answer["final_answer"] = value.strip().casefold() == "true"
        repairs.append("boolean_string")
    elif qtype == "numeric" and isinstance(value, str):
        match = _NUMERIC_WITH_UNIT.match(value)
        if match:
            prefix, suffix = (match["prefix"] or "").strip(), (match["suffix"] or "").strip()
            unit = suffix or prefix
            plain = _plain_number(match["value"])
            if plain != value.strip():
                answer["final_answer"] = plain
                repairs.append("numeric_representation")
            if unit and not answer.get("unit", "").strip():
                answer["unit"] = unit
                repairs.append("unit_moved")
    return answer, repairs


# ---------------------------------------------------------------- final-answer salvage

_FINAL_LINE = re.compile(r"final answer(?:\s+is)?[\s*_#]*[:=]?[\s*_]*\n*[\s*_]*([^\n]*)", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def salvage(draft, qid, qtype):
    """Build a contract record from a draft when the model never produced valid JSON."""
    lines = [line.strip().strip("*_$ ") for line in _FINAL_LINE.findall(draft or "")]
    lines = [line for line in lines if line]
    text = lines[-1] if lines else ""
    boxed = _BOXED.search(text)
    text = boxed[1].strip() if boxed else text
    if not text and qtype in {"text", "other"}:
        paragraphs = [part.strip() for part in (draft or "").split("\n\n") if part.strip()]
        text = paragraphs[-1] if paragraphs else ""
    value = text or None
    if value is not None:
        if qtype == "true_false":
            lowered = value.casefold().rstrip(".")
            value = {"true": True, "false": False}.get(lowered)
        elif qtype == "single_mcq":
            match = re.fullmatch(r"(?:option\s+)?[(\[]?([A-Za-z0-9]{1,4})[)\].]?", value, re.IGNORECASE)
            value = match[1] if match else value
        elif qtype == "multiple_select":
            tokens = [t for t in re.split(r"[,;\s]+(?:and\s+)?", value) if t]
            value = [t.strip("()[].") for t in tokens] if all(len(t.strip("()[].")) <= 4 for t in tokens) else None
        elif qtype == "matching":
            value = None  # a matching object cannot be recovered safely from prose
    answer = {"question_id": qid, "final_answer": value, "unit": "", "worked_solution": draft or "",
              "answerable": value is not None or bool((draft or "").strip()), "limitation": ""}
    return repair(answer, qtype)[0]


def parse_lenient(text):
    """Parse a contract response with slips that do not change its meaning.

    Handles code fences, text around the object, LaTeX backslashes left unescaped and
    raw newlines inside strings. A missing limitation field is filled with "".
    """
    body = (text or "").strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object")
    body = body[start:end + 1]
    try:
        value = json.loads(body, strict=False)
    except json.JSONDecodeError:
        value = json.loads(re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", body), strict=False)
    if isinstance(value, dict) and isinstance(value.get("answers"), list):
        for item in value["answers"]:
            if isinstance(item, dict):
                item.setdefault("limitation", "")
                item.setdefault("unit", "")
    return value


def unanswered(qid):
    """Explicit record for a question without an answer; the grader awards it no points."""
    return {"question_id": qid, "final_answer": None, "unit": "", "worked_solution": "",
            "answerable": False, "limitation": "No valid answer was produced."}


# ---------------------------------------------------------------- coverage

_SUBLABEL_ID = re.compile(r"[._(-][A-Za-z0-9]+\)?$")


def question_scope(markdown, qid, ids):
    """Text of question ``qid`` alone, or "" when its boundaries cannot be found safely."""
    if _SUBLABEL_ID.search(qid):
        return ""  # the unit is already one sub-part
    def heading(identifier):
        core = re.sub(r"^(?:q|question|problem|exercise|task)[ ._-]*", "", identifier, flags=re.IGNORECASE)
        return re.compile(rf"^[\s#*_]*(?:(?:question|problem|exercise|task|aufgabe|q)[ .]*)?{re.escape(core)}\b[.:)]?",
                          re.IGNORECASE | re.MULTILINE)
    matches = list(heading(qid).finditer(markdown or ""))
    if len(matches) != 1:
        return ""
    start, end = matches[0].end(), len(markdown)
    for other in ids:
        if other != qid and not _SUBLABEL_ID.search(other):
            for match in heading(other).finditer(markdown):
                if match.start() > start:
                    end = min(end, match.start())
    return markdown[start:end]


def sub_parts(scope):
    """Consecutive printed labels a, b, c... at line starts; [] when there are fewer than two."""
    found = {m[1].casefold() for m in re.finditer(r"^[\s*_#]*(?:part\s+)?\(?([a-hA-H])[).:](?=\s)", scope or "", re.MULTILINE)}
    labels = []
    for letter in "abcdefgh":
        if letter not in found:
            break
        labels.append(letter)
    return labels if len(labels) >= 2 else []


def check_coverage(answer, scope=""):
    issues = []
    if answer["answerable"] is False:
        if answer["limitation"].strip():
            return [Issue("coverage", "declared_unanswerable", "The question is declared unanswerable.", blocking=False)]
        return [Issue("coverage", "unanswered_no_limitation",
                      "The answer is marked unanswerable without saying why. Answer it, or state the concrete limitation.")]
    if answer["final_answer"] is None or answer["final_answer"] in ("", [], {}):
        issues.append(Issue("coverage", "missing_final_answer", "final_answer is empty although answerable is true."))
    if not answer["worked_solution"].strip():
        issues.append(Issue("coverage", "missing_worked_solution", "worked_solution is empty; show the reasoning and calculations."))
    text = answer["worked_solution"] + "\n" + str(answer["final_answer"])
    missing = [label for label in sub_parts(scope)
               if not re.search(rf"(?<![A-Za-z0-9])\(?{label}[).:](?=\s|$)|\bpart\s+{label}\b", text, re.IGNORECASE | re.MULTILINE)]
    if missing:
        issues.append(Issue("coverage", "missing_sub_parts",
                            "These printed sub-parts have no labelled answer: " + ", ".join(f"({m})" for m in missing)
                            + ". Answer each one, keeping its label."))
    return issues


# ---------------------------------------------------------------- format

def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return False
    try:
        return Decimal(str(value)).is_finite()
    except InvalidOperation:
        return False


def check_format(answer, qtype):
    issues = []
    def issue(code, message):
        issues.append(Issue("format", code, message))
    if "```" in answer["worked_solution"] and re.search(r"```(?:calc|web|rag)\b", answer["worked_solution"]):
        issue("tool_block_in_answer", "worked_solution still contains tool blocks; replace them with their results.")
    value = answer["final_answer"]
    if answer["answerable"] is False or value is None:
        return issues
    if qtype == "single_mcq" and not (isinstance(value, str) and value.strip() and len(value.strip()) <= 40):
        issue("mcq_token", "For a single MCQ, final_answer must be one option token as a string.")
    elif qtype == "true_false" and type(value) is not bool:
        issue("boolean", "For true/false, final_answer must be a JSON boolean.")
    elif qtype == "multiple_select":
        if not isinstance(value, list) or not value or not all(isinstance(v, (str, int)) for v in value):
            issue("select_list", "For multiple select, final_answer must be a nonempty list of option tokens.")
        elif len({str(v).strip().casefold() for v in value}) != len(value):
            issue("select_duplicates", "The list of selected options contains duplicates.")
    elif qtype == "matching":
        if not isinstance(value, dict) or not value or not all(isinstance(v, (str, int, float, bool)) for v in value.values()):
            issue("matching_object", "For matching, final_answer must be an object of left-to-right pairs.")
    elif qtype == "numeric" and not _finite_number(value):
        issue("numeric_value", "For numeric, final_answer must be one number, with the unit in the unit field.")
    elif qtype == "text" and not (isinstance(value, str) and value.strip()):
        issue("text_value", "For a text question, final_answer must be nonempty text.")
    return issues


# ---------------------------------------------------------------- calculations

_LATEX = ((r"\\times|\\cdot|×|·", "*"), (r"\\div|÷", "/"), (r"−|–", "-"), (r"\\[,;! ]|\\left|\\right|\\%?\$|\$", ""), (r"\\%", "%"))
_FRACTION = re.compile(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}")
_VALUE = r"\d[\d,']*(?:\.\d+)?%?"
_EQUATION = re.compile(rf"(?<![\w.^/*+-])(?P<lhs>\(*{_VALUE}\)*(?:\s*(?:\*\*|\^|[-+*/])\s*\(*-?{_VALUE}\)*(?:\^\{{?-?\d+\}}?)?\)*)+)\s*=\s*"
                       rf"(?P<rhs>-?\d[\d,']*(?:\.\d+)?)(?P<percent>\s*%)?(?![\w.]|\s*[-+*/^]\s*\d)")


def _normalize(text):
    while _FRACTION.search(text):
        text = _FRACTION.sub(r"((\1)/(\2))", text)
    for pattern, replacement in _LATEX:
        text = re.sub(pattern, replacement, text)
    return re.sub(r"\^\{(-?\d+)\}", r"^\1", text)


def _clean_number(text):
    return re.sub(r"(?<=\d)[,'](?=\d{3}(?!\d))", "", text)


def _close(computed, stated, decimals):
    allowed = max(0.5 * 10 ** -decimals * 1.01, abs(stated) * RELATIVE_TOLERANCE)
    return abs(computed - stated) <= allowed


def equations(text):
    """Pure-number equations written in a solution, as (expression, stated, decimals, percent)."""
    found = []
    for match in _EQUATION.finditer(_normalize(text or "")):
        if re.fullmatch(r"\d+-\d+", match["lhs"]):
            continue  # a range such as 2020-2021, not a subtraction
        lhs = _clean_number(match["lhs"]).replace("^", "**")
        lhs = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", lhs)
        rhs = _clean_number(match["rhs"])
        if "," in rhs or "'" in rhs or "," in lhs:
            continue  # e.g. a decimal comma: ambiguous, so it is not checked
        decimals = len(rhs.split(".")[1]) if "." in rhs else 0
        found.append((lhs, float(rhs), decimals, bool(match["percent"])))
    return found[:MAX_EQUATIONS]


def check_calculations(answer):
    issues, wrong = [], []
    for expression, stated, decimals, percent in equations(answer["worked_solution"]):
        try:
            value = evaluate("value = " + expression)[-1][1]
        except (CalculatorError, SyntaxError, IndexError, ArithmeticError, TypeError, ValueError):
            continue
        if not isinstance(value, (int, float)):
            continue
        targets = [stated, stated / 100] if percent else [stated]
        if not any(_close(value, target, decimals + (2 if target != stated else 0)) for target in targets):
            wrong.append(f"{expression} = {stated:g} (recomputed: {value:.10g})")
    if wrong:
        issues.append(Issue("calculations", "arithmetic_mismatch",
                            "These equations are wrong: " + "; ".join(wrong[:10]) + ". Correct them and everything that depends on them."))
    final = answer["final_answer"]
    if answer["answerable"] is not False and _finite_number(final) and answer["worked_solution"].strip():
        value = float(Decimal(str(final)))
        numbers = [float(_clean_number(n)) for n in re.findall(r"\d[\d,']*(?:\.\d+)?(?:[eE][-+]?\d+)?", _normalize(answer["worked_solution"]))
                   if _is_float(_clean_number(n))]
        scaled = [abs(value), abs(value) * 100, abs(value) / 100]
        if numbers and not any(math.isclose(target, n, rel_tol=0.01, abs_tol=0.5 * 10 ** -_decimals(final))
                               for target in scaled for n in numbers):
            issues.append(Issue("calculations", "final_not_in_work",
                                f"The final answer {final} does not appear in the worked solution. Make them agree."))
    return issues


def _is_float(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def _decimals(value):
    text = str(value)
    return len(text.split(".")[1]) if "." in text and "e" not in text.lower() else 0


# ---------------------------------------------------------------- citations

CITATION = re.compile(r"\[(S\d+)\]")


def cited_ids(answer):
    return list(dict.fromkeys(CITATION.findall(answer["worked_solution"] + " " + str(answer["final_answer"]))))


def check_citations(answer, ledger):
    """Markers must resolve to returned sources. Whether a source supports a claim is not decided here."""
    known = {source["source_id"]: source for source in ledger}
    cited, issues = cited_ids(answer), []
    unknown = [c for c in cited if c not in known]
    if unknown:
        issues.append(Issue("citations", "unknown_source",
                            "These citations match no returned source: " + ", ".join(unknown) + ". Remove them or cite a returned source."))
    invalid = [c for c in cited if c in known and source_problem(known[c])]
    if invalid:
        issues.append(Issue("citations", "invalid_source", "These sources lack URL/date or document/page: " + ", ".join(invalid) + "."))
    if ledger and not cited and answer["answerable"] is not False:
        issues.append(Issue("citations", "no_citations",
                            "Retrieved sources were available but none is cited. Cite each one you relied on as [S1], "
                            "or state in worked_solution that none was used."))
    return issues


def check_answer(answer, qtype, *, scope="", ledger=()):
    return [*check_coverage(answer, scope), *check_format(answer, qtype),
            *check_calculations(answer), *check_citations(answer, list(ledger))]
