"""LangGraph orchestration: one branch per (model, question), each running

    solve <-> calculate / web_search (bounded)  ->  check or format  ->  structured answer

The graph never performs I/O itself. ``make_calls(job)`` supplies coroutines
bound to that model and question's pages:

* ``text(prompt, step)``  -> {"status", "text", "error_category"}
* ``final(prompt, step)`` -> {"answer": dict | None, "error_category"}
* ``search(queries)``     -> formatted results string

so all transport, budgets, retries and persistence stay in the shared runner.
"""

from dataclasses import asdict, dataclass, field, replace
import asyncio
import hashlib
import json
import operator
import re
from time import perf_counter
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import prompts
from .calculator import extract_blocks, run_blocks
from .checks import Issue, check_answer, question_scope, repair, salvage
from .tools import REGISTRY, requests_in, run_requests

MAX_CALC_ROUNDS = 3
MAX_REVISIONS = 2
# A model that fails to answer gets no points for that question; these say nothing about
# the model's ability (transport, budgets, context limits) and leave the paper ungraded.
MODEL_FAILURES = {"invalid_harness_answer", "empty_answer", "no_answer", "incomplete_answer", "refused"}

from .calculator import extract_blocks as extract_calc_blocks, run_blocks as run_calc_blocks
from .web_search import extract_blocks as extract_search_blocks
MAX_SEARCH_ROUNDS = 2


@dataclass(frozen=True)
class Policy:
    """Frozen solving policy evaluated on benchmark cases and optimized by the outer loop."""
    version: str = "v1"
    context_strategy: str = "c3"  # "c3" | "plain" | "none"
    prompt_identifiers: dict = field(default_factory=lambda: {"solve": "standard", "critique": "textgrad"})
    tools: tuple = ("calculator",)
    review_limit: int = 1  # 0 = no critique/revision, 1 = bounded single critique pass
    budget_settings: dict = field(default_factory=lambda: {"max_calc_rounds": MAX_CALC_ROUNDS, "max_revisions": 1})

    @property
    def policy_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {**asdict(self), "tools": list(self.tools), "policy_hash": self.policy_hash}

    @classmethod
    def from_dict(cls, data: dict) -> "Policy":
        return cls(
            version=data.get("version", "v1"),
            context_strategy=data.get("context_strategy", "c3"),
            prompt_identifiers=dict(data.get("prompt_identifiers", {"solve": "standard", "critique": "textgrad"})),
            tools=tuple(data.get("tools", ("calculator",))),
            review_limit=int(data.get("review_limit", 1)),
            budget_settings=dict(data.get("budget_settings", {"max_calc_rounds": MAX_CALC_ROUNDS, "max_revisions": 1})),
        )

    def to_variant(self, name: str = "custom-policy") -> "Variant":
        has_calc = "calculator" in self.tools
        has_web = "websearch" in self.tools or "web_search" in self.tools
        extra = tuple(t for t in self.tools if t not in {"calculator", "websearch", "web_search"})
        max_rev = min(self.review_limit, self.budget_settings.get("max_revisions", self.review_limit))
        max_calc = int(self.budget_settings.get("max_calc_rounds", MAX_CALC_ROUNDS))
        return Variant(
            name=name,
            calculator=has_calc,
            check=True,
            explicit_checks=True,
            max_revisions=max_rev,
            extra_tools=extra,
            websearch=has_web,
            c3=(self.context_strategy == "c3"),
            critique=(self.prompt_identifiers.get("critique") == "textgrad" and max_rev > 0),
            max_calc_rounds=max_calc,
            solve_prompt_id=self.prompt_identifiers.get("solve", "standard"),
            critique_prompt_id=self.prompt_identifiers.get("critique", "textgrad"),
        )


@dataclass
class StageTrace:
    stage_name: str
    status: str = "success"
    duration_seconds: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error_category: str = ""
    details: dict = field(default_factory=dict)


@dataclass
class Attempt:
    """Standardized output record for one (case, policy) execution."""
    case_id: str
    model: str
    policy_hash: str
    status: str  # "success" | "error" | "refused"
    answer: dict | None
    check_results: list[dict]
    stage_traces: list[dict]
    usage_by_stage: dict[str, dict]
    error_category: str = ""
    revisions: int = 0
    salvaged: bool = False
    repairs: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Variant:
    name: str
    calculator: bool
    check: bool  # model review in the final step; otherwise a faithful format step
    explicit_checks: bool = False  # coverage, format, calculations, citations + salvage + unanswered policy
    max_revisions: int = 0
    extra_tools: tuple = ()  # REGISTRY names, e.g. the teammates' web and RAG tools
    websearch: bool = False
    c3: bool = False
    critique: bool = False
    max_calc_rounds: int = MAX_CALC_ROUNDS
    solve_prompt_id: str = "standard"
    critique_prompt_id: str = "textgrad"

    @property
    def direct(self):
        # Without calculator, web search, or check, question-wise solving is a single structured call.
        return not self.calculator and not self.check and not self.websearch

    @property
    def tools(self):
        return [REGISTRY[name] for name in (("calculator",) if self.calculator else ()) + self.extra_tools]


VARIANTS = {variant.name: variant for variant in (
    Variant("harness-v1", True, True),
    Variant("harness-v1-nocalc", False, True),
    Variant("harness-v1-nocheck", True, False),
    Variant("harness-v1-splitonly", False, False),
    Variant("harness-v2", True, True, True, MAX_REVISIONS),
    Variant("harness-v2-format", True, False, True, MAX_REVISIONS),
    Variant("harness-v2-nocalc", False, True, True, MAX_REVISIONS),
    Variant("harness-v2-norevise", True, True, True, 0),
    Variant("harness-web", True, True, websearch=True),
    Variant("harness-web-nocalc", False, True, websearch=True),
    Variant("harness-web-nocheck", True, False, websearch=True),
    Variant("harness-web-only", False, False, websearch=True),
)}


def strip_reasoning(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


class _UnitState(TypedDict, total=False):
    job: dict
    draft: str
    last_status: str
    calc_rounds: int
    calc_results: list
    calc_variables: dict
    search_rounds: int
    search_results: list
    answer: dict
    error_category: str
    steps: Annotated[list, operator.add]
    revisions: int
    cycle_rounds: int
    issues: list
    ledger: list
    salvaged: bool
    repairs: list
    tool_problems: list


class _PaperState(TypedDict, total=False):
    jobs: list
    results: Annotated[list, operator.add]


def _unit_graph(calls, variant, prepare_modules=False):
    def prepare(state):
        traces = calls.prepare_modules()
        return {"steps": [{"step": "module:" + trace["id"], "status": trace["status"]} for trace in traces]}

    async def direct(state):
        job = state["job"]
        result = await calls.final(prompts.fill(prompts.DIRECT, qid=job["qid"], qtype=job["qtype"],
                                  c3=variant.c3, outline=prompts.outline(job)), "direct")
        return {"answer": result["answer"], "error_category": result["error_category"],
                "steps": [{"step": "direct", "error_category": result["error_category"]}]}

    async def solve(state):
        job = state["job"]
        calc_rounds = state.get("calc_rounds", 0)
        search_rounds = state.get("search_rounds", 0)
        total_rounds = calc_rounds + search_rounds

        tools = []
        if variant.websearch and search_rounds < MAX_SEARCH_ROUNDS:
            tools.append(prompts.WEB_SEARCH)
        if variant.calculator and calc_rounds < MAX_CALC_ROUNDS:
            tools.append(prompts.CALCULATOR)

        prompt = prompts.fill(prompts.SOLVE, qid=job["qid"], qtype=job["qtype"], tools="".join(tools),
                              c3=variant.c3, outline=prompts.outline(job))
        if total_rounds:
            sections = []
            calc_res = state.get("calc_results", [])
            if calc_res:
                sections.append("Exact calculator results for the calc blocks in that draft:\n<<<RESULTS\n"
                                + "\n\n".join(calc_res) + "\nRESULTS>>>")
            search_res = state.get("search_results", [])
            if search_res:
                sections.append("Relevant web search results for the search blocks in that draft:\n<<<SEARCH_RESULTS\n"
                                + "\n\n".join(search_res) + "\nSEARCH_RESULTS>>>")

            can_calc = variant.calculator and calc_rounds < MAX_CALC_ROUNDS
            can_search = variant.websearch and search_rounds < MAX_SEARCH_ROUNDS
            if can_calc and can_search:
                more_msg = prompts.MORE_TOOLS
            elif can_calc:
                more_msg = prompts.MORE_CALC
            elif can_search:
                more_msg = prompts.MORE_SEARCH
            else:
                more_msg = prompts.NO_MORE_TOOLS

            prompt += prompts.fill(prompts.CONTINUE, qid=job["qid"],
                                   results_section="\n\n".join(sections),
                                   draft=state["draft"],
                                   more=more_msg)

        result = await calls.text(prompt, f"solve-{total_rounds}")
        update = {"last_status": result["status"],
                  "steps": [{"step": f"solve-{total_rounds}", "status": result["status"], "error_category": result["error_category"]}]}
        text = strip_reasoning(result["text"])
        if result["status"] in {"success", "incomplete"} and text:
            update["draft"] = text
        if not text and not state.get("draft"):
            update["error_category"] = result["error_category"] or "empty_answer"
        return update

    def after_solve(state):
        if not state.get("draft"):
            return END
        if state["last_status"] != "success":
            return "finalize"
        if (variant.websearch and state.get("search_rounds", 0) < MAX_SEARCH_ROUNDS
                and extract_search_blocks(state["draft"])):
            return "search"
        if (variant.calculator and state.get("calc_rounds", 0) < MAX_CALC_ROUNDS
                and extract_calc_blocks(state["draft"])):
            return "calculate"
        return "finalize"

    def calculate(state):
        variables = dict(state.get('calc_variables', {}))
        return {"calc_rounds": state.get("calc_rounds", 0) + 1,
                "calc_variables": variables,
                "calc_results": [*state.get("calc_results", []), run_calc_blocks(extract_calc_blocks(state["draft"]), variables)]}

    async def search(state):
        queries = extract_search_blocks(state["draft"])
        calculated = (await asyncio.to_thread(calculate, state) if variant.calculator
                      and state.get('calc_rounds', 0) < MAX_CALC_ROUNDS
                      and extract_calc_blocks(state['draft']) else {})
        results_text = await calls.search(queries)
        return {**calculated, "search_rounds": state.get("search_rounds", 0) + 1,
                "search_results": [*state.get("search_results", []), results_text]}

    async def finalize(state):
        job = state["job"]
        calc_res = state.get("calc_results", [])
        search_res = state.get("search_results", [])
        template = prompts.CHECK if variant.check else prompts.FORMAT
        calc_note = " (the calculator results below are exact)" if calc_res else ""
        search_note = " (cite relevant web sources with URL and date)" if search_res else ""
        prompt = prompts.fill(template, qid=job["qid"], qtype=job["qtype"],
                              c3=variant.c3, outline=prompts.outline(job) if variant.c3 else "",
                              calc_note=calc_note,
                              search_note=search_note,
                              draft=state["draft"],
                              calc_section=prompts.calc_section(calc_res),
                              search_section=prompts.search_section(search_res))
        step = "check" if variant.check else "format"
        result = await calls.final(prompt, step)
        return {"answer": result["answer"], "error_category": result["error_category"],
                "steps": [{"step": step, "error_category": result["error_category"]}]}

    # ---- explicit checks and bounded revision (harness-v2)
    def _step_metrics(started, result=None):
        metrics = {"duration_seconds": round(perf_counter() - started, 6)}
        if isinstance(result, dict):
            usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
            prompt_tok = result.get("prompt_tokens", usage.get("prompt_tokens"))
            comp_tok = result.get("completion_tokens", usage.get("completion_tokens"))
            if prompt_tok is not None:
                metrics["prompt_tokens"] = prompt_tok
            if comp_tok is not None:
                metrics["completion_tokens"] = comp_tok
        return metrics

    def _budget_left(state):
        # Each revision may use one more tool round, so the whole loop stays bounded.
        max_calc = getattr(variant, "max_calc_rounds", MAX_CALC_ROUNDS)
        return state.get("calc_rounds", 0) < max_calc + state.get("revisions", 0)

    async def solve_v2(state):
        started = perf_counter()
        job, revisions, cycle = state["job"], state.get("revisions", 0), state.get("cycle_rounds", 0)
        usable = variant.tools if _budget_left(state) else []
        solve_template = prompts.get_prompt("solve", getattr(variant, "solve_prompt_id", "standard"))
        prompt = prompts.fill(solve_template, qid=job["qid"], qtype=job["qtype"],
                              c3=variant.c3, outline=prompts.outline(job),
                              tools="".join(tool.instructions for tool in usable))
        prompt += prompts.context_section(job, c3=variant.c3)
        if revisions and not cycle:
            prompt += prompts.fill(prompts.REVISE, qid=job["qid"], draft=state["draft"],
                                   issues="\n".join("- " + issue.message for issue in state["issues"]))
        elif cycle:
            prompt += prompts.fill(prompts.TOOL_RESULTS, qid=job["qid"], draft=state["draft"], results="\n\n".join(state["calc_results"]),
                                   more=prompts.MORE_CALC if usable else prompts.NO_MORE_CALC)
        prompt += prompts.source_section(state.get("ledger", []))
        step = f"revise-{revisions}-{cycle}" if revisions else f"solve-{cycle}"
        result = await calls.text(prompt, step)
        update = {"last_status": result["status"],
                  "steps": [{"step": step, "status": result["status"], "error_category": result["error_category"],
                             **_step_metrics(started, result)}]}
        text = strip_reasoning(result["text"])
        if result["status"] in {"success", "incomplete"} and text:
            update["draft"] = text
        if not text and not state.get("draft"):
            update["error_category"] = result["error_category"] or "empty_answer"
        return update

    def after_solve_v2(state):
        if not state.get("draft"):
            return END
        if state.get("answer") and state["last_status"] != "success":
            return END  # a failed revision keeps the answer already checked
        if state["last_status"] == "success" and _budget_left(state) and requests_in(state["draft"], variant.tools):
            return "act"
        return "finalize_v2"

    async def act(state):
        ledger = list(state.get("ledger", []))
        variables = dict(state.get('calc_variables', {}))
        results, problems = await run_requests(requests_in(state["draft"], variant.tools),
            {**state["job"], '_calculator_variables': variables}, ledger)
        return {"calc_rounds": state.get("calc_rounds", 0) + 1, "cycle_rounds": state.get("cycle_rounds", 0) + 1,
                "calc_variables": variables,
                "calc_results": [*state.get("calc_results", []), results], "ledger": ledger,
                "tool_problems": [*state.get("tool_problems", []), *problems]}

    async def finalize_v2(state):
        started = perf_counter()
        job, results = state["job"], state.get("calc_results", [])
        template = prompts.CHECK if variant.check else prompts.FORMAT
        prompt = prompts.fill(template, qid=job["qid"], qtype=job["qtype"],
                              c3=variant.c3, outline=prompts.outline(job) if variant.c3 else "",
                              calc_note=" (the calculator results below are exact)" if results else "", draft=state["draft"],
                              calc_section=prompts.calc_section(results) + prompts.source_section(state.get("ledger", [])))
        step = ("check" if variant.check else "format") + (f"-{state['revisions']}" if state.get("revisions") else "")
        result = await calls.final(prompt, step)
        answer, salvaged = result["answer"], False
        category = result["error_category"]
        steps = [{"step": step, "error_category": category, **_step_metrics(started, result)}]
        reviewed = strip_reasoning(result.get("text", ""))
        if answer is None and variant.check and category in MODEL_FAILURES and reviewed:
            # The review came back as prose: transfer it into the contract once.
            transfer_start = perf_counter()
            prompt = prompts.fill(prompts.FORMAT, qid=job["qid"], qtype=job["qtype"], draft=reviewed,
                                  c3=variant.c3, outline=prompts.outline(job) if variant.c3 else "",
                                  calc_section=prompts.calc_section(results) + prompts.source_section(state.get("ledger", [])))
            retry = await calls.final(prompt, step + "-transfer")
            answer, category = retry["answer"], retry["error_category"]
            steps.append({"step": step + "-transfer", "error_category": category, **_step_metrics(transfer_start, retry)})
        if answer is None:
            if state.get("answer"):  # keep the earlier valid answer
                return {"error_category": "", "steps": steps}
            if category in MODEL_FAILURES and state["draft"].strip() and not extract_blocks(state["draft"]):
                # Prefer the reviewed text when it states a final answer.
                source = reviewed if reviewed and "final answer" in reviewed.casefold() else state["draft"]
                answer, salvaged, category = salvage(source, job["qid"], job["qtype"]), True, ""
                steps.append({"step": "salvage", "error_category": ""})
            else:
                return {"error_category": category, "steps": steps}
        answer, repairs = repair(answer, job["qtype"])
        return {"answer": answer, "error_category": category, "steps": steps, "salvaged": salvaged or state.get("salvaged", False),
                "repairs": [*state.get("repairs", []), *repairs]}

    def verify(state):
        started = perf_counter()
        job = state["job"]
        question_text = getattr(calls, "question_text", "")
        scope = question_scope(question_text, job["qid"], job.get("question_ids", ()))
        try:
            issues = check_answer(state["answer"], job["qtype"], scope=scope, ledger=state.get("ledger", []))
        except Exception as error:  # a bug in a check must never lose a finished answer
            issues = [Issue("internal", "check_failed:" + type(error).__name__, "", blocking=False)]
        if state.get("salvaged"):
            # The model cannot produce the format: asking again would only spend calls.
            issues = [replace(issue, blocking=False) if issue.code == "missing_final_answer" else issue for issue in issues]
        return {"issues": issues, "steps": [{"step": "verify", "issues": [issue.record() for issue in issues],
                                             **_step_metrics(started)}]}

    use_critique = getattr(variant, "critique", False)

    def after_verify(state):
        if state.get("revisions", 0) >= variant.max_revisions:
            return END
        blocking = any(issue.blocking for issue in state["issues"])
        if use_critique:
            return "critique" if (blocking or state.get("revisions", 0) == 0) else END
        return "prepare_revision" if blocking else END

    def prepare_revision(state):
        issues = [issue for issue in state["issues"] if issue.blocking]
        return {"issues": issues, "revisions": state.get("revisions", 0) + 1, "cycle_rounds": 0}

    async def critique(state):
        started = perf_counter()
        job = state["job"]
        critique_template = prompts.get_prompt("critique", getattr(variant, "critique_prompt_id", "textgrad"))
        prompt = prompts.fill(
            critique_template,
            qid=job["qid"],
            qtype=job["qtype"],
            draft=state.get("draft", ""),
            issues_section=prompts.issues_section(state.get("issues", [])),
            calc_section=prompts.calc_section(state.get("calc_results", [])),
            search_section=prompts.search_section(state.get("search_results", []))
        )
        step_name = f"critique-{state.get('revisions', 0)}"
        result = await calls.text(prompt, step_name)
        critique_text = strip_reasoning(result.get("text", "")).strip()
        steps = [{"step": step_name, "status": result.get("status", "success"),
                  "error_category": result.get("error_category", ""), **_step_metrics(started, result)}]

        # Keep existing blocking deterministic issues and append TextGrad feedback if any.
        issues = [issue for issue in state.get("issues", []) if issue.blocking]
        if critique_text and "NO_ISSUES_FOUND" not in critique_text.upper():
            issues.append(Issue("critique", "textgrad_critique", critique_text, blocking=True))
        needs_revision = any(issue.blocking for issue in issues)
        revisions = state.get("revisions", 0) + (1 if needs_revision else 0)
        return {"issues": issues, "revisions": revisions, "cycle_rounds": 0, "steps": steps}

    def after_critique(state):
        return "solve" if any(issue.blocking for issue in state.get("issues", [])) else END

    def after_finalize(state):
        return "verify" if state.get("answer") else END

    graph = StateGraph(_UnitState)
    entry = "prepare_modules" if prepare_modules else START
    if prepare_modules:
        graph.add_node("prepare_modules", prepare)
        graph.add_edge(START, "prepare_modules")
    if variant.explicit_checks:
        rev_node = "critique" if use_critique else "prepare_revision"
        nodes = [("solve", solve_v2), ("act", act), ("finalize_v2", finalize_v2), ("verify", verify)]
        if use_critique:
            nodes.append(("critique", critique))
        else:
            nodes.append(("prepare_revision", prepare_revision))
        for name, node in nodes:
            graph.add_node(name, node)
        graph.add_edge(entry, "solve")
        graph.add_conditional_edges("solve", after_solve_v2, ["act", "finalize_v2", END])
        graph.add_edge("act", "solve")
        graph.add_conditional_edges("finalize_v2", after_finalize, ["verify", END])
        graph.add_conditional_edges("verify", after_verify, [rev_node, END])
        if use_critique:
            graph.add_conditional_edges("critique", after_critique, ["solve", END])
        else:
            graph.add_edge("prepare_revision", "solve")
    elif variant.direct:
        graph.add_node("direct", direct)
        graph.add_edge(entry, "direct")
        graph.add_edge("direct", END)
    else:
        graph.add_node("solve", solve)
        graph.add_node("calculate", calculate)
        graph.add_node("search", search)
        graph.add_node("finalize", finalize)
        graph.add_edge(entry, "solve")
        graph.add_conditional_edges("solve", after_solve, ["search", "calculate", "finalize", END])
        graph.add_edge("calculate", "solve")
        graph.add_edge("search", "solve")
        graph.add_edge("finalize", END)
    return graph.compile()


async def run_jobs(jobs, make_calls, variant, *, prepare_modules=False, max_concurrency=32, on_result=None):
    """Run every (model, question) job in parallel; returns one result per job, in job order."""
    async def unit(state):
        job = state["job"]
        out = await _unit_graph(make_calls(job), variant, prepare_modules).ainvoke(
            {"job": job, "calc_rounds": 0, "calc_results": [], "search_rounds": 0, "search_results": [], "steps": []}, {"recursion_limit": 100})
        result={"index": job["index"], "model": job["model"], "qid": job["qid"],
                             "answer": out.get("answer"),
                             "error_category": "" if out.get("answer") else (out.get("error_category") or "no_answer"),
                             "calc_rounds": out.get("calc_rounds", 0), "calc_results": out.get("calc_results", []),
                             "search_rounds": out.get("search_rounds", 0), "search_results": out.get("search_results", []),
                             "steps": out["steps"], "revisions": out.get("revisions", 0),
                             "issues": [issue.record() for issue in out.get("issues", [])],
                             "sources": out.get("ledger", []), "salvaged": out.get("salvaged", False),
                             "repairs": out.get("repairs", []), "tool_problems": out.get("tool_problems", [])}
        if on_result is not None:
            await on_result(result)
        return {"results":[result]}

    graph = StateGraph(_PaperState)
    graph.add_node("unit", unit)
    graph.add_conditional_edges(START, lambda state: [Send("unit", {"job": job}) for job in state["jobs"]], ["unit"])
    graph.add_edge("unit", END)
    indexed = [{**job, "index": index} for index, job in enumerate(jobs)]
    state = await graph.compile().ainvoke({"jobs": indexed, "results": []}, {"max_concurrency": max_concurrency})
    return sorted(state["results"], key=lambda item: item["index"])


async def solve(case: Any, policy: Policy, calls: Any = None) -> Attempt:
    """Standard Person 1 Seam: solve(case, policy) -> Attempt.

    Accepts a case (dict or object with qid/qtype) and a frozen Policy,
    orchestrates execution, and returns an Attempt containing the final answer,
    deterministic check results, stage traces, and usage accounting.
    """
    if calls is None:
        raise ValueError("solve() requires a `calls` adapter with async .text() and .final() methods.")
    job = {
        "qid": getattr(case, "case_id", None) or (case["qid"] if isinstance(case, dict) and "qid" in case else case.get("case_id", "Q1")),
        "qtype": getattr(case, "question_type", None) or (case.get("qtype") if isinstance(case, dict) else getattr(case, "qtype", "text")),
        "model": getattr(case, "model", None) or (case.get("model", "evaluation-model") if isinstance(case, dict) else "evaluation-model"),
        "labels": getattr(case, "labels", None) or (case.get("labels", ()) if isinstance(case, dict) else ()),
        "locator": getattr(case, "locator", None) or (case.get("locator", "") if isinstance(case, dict) else ""),
    }
    if isinstance(case, dict):
        for k, v in case.items():
            if k not in job:
                job[k] = v

    variant = policy.to_variant()
    graph = _unit_graph(calls, variant)
    initial_state = {
        "job": job,
        "calc_rounds": 0,
        "calc_results": [],
        "search_rounds": 0,
        "search_results": [],
        "steps": [],
    }
    out = await graph.ainvoke(initial_state, {"recursion_limit": 100})

    answer = out.get("answer")
    err = "" if answer else (out.get("error_category") or "no_answer")
    status = "success" if answer else ("refused" if err == "refused" else "error")

    # Aggregate usage accounting across stages
    usage_by_stage = {}
    stage_traces = []
    for step in out.get("steps", []):
        name = step.get("step", "unknown")
        stage_traces.append(step)
        usage_by_stage[name] = {
            "status": step.get("status", "success"),
            "error_category": step.get("error_category", ""),
            "prompt_tokens": step.get("prompt_tokens"),
            "completion_tokens": step.get("completion_tokens"),
            "duration_seconds": step.get("duration_seconds", 0.0),
        }

    return Attempt(
        case_id=job["qid"],
        model=job["model"],
        policy_hash=policy.policy_hash,
        status=status,
        answer=answer,
        check_results=[issue.record() if hasattr(issue, "record") else issue for issue in out.get("issues", [])],
        stage_traces=stage_traces,
        usage_by_stage=usage_by_stage,
        error_category=err,
        revisions=out.get("revisions", 0),
        salvaged=out.get("salvaged", False),
        repairs=out.get("repairs", []),
    )

