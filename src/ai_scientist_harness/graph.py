"""LangGraph orchestration: one branch per (model, question), each running

    solve <-> calculate (bounded)  ->  check or format  ->  structured answer

The graph never performs I/O itself. ``make_calls(job)`` supplies two coroutines
bound to that model and question's pages:

* ``text(prompt, step)``  -> {"status", "text", "error_category"}
* ``final(prompt, step)`` -> {"answer": dict | None, "error_category"}

so all transport, budgets, retries and persistence stay in the shared runner.
"""

from dataclasses import dataclass
import operator
import re
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import prompts
from .calculator import extract_blocks, run_blocks

MAX_CALC_ROUNDS = 3


@dataclass(frozen=True)
class Variant:
    name: str
    calculator: bool
    check: bool

    @property
    def direct(self):
        # Without calculator or check, question-wise solving is a single structured call.
        return not self.calculator and not self.check


VARIANTS = {variant.name: variant for variant in (
    Variant("harness-v1", True, True),
    Variant("harness-v1-nocalc", False, True),
    Variant("harness-v1-nocheck", True, False),
    Variant("harness-v1-splitonly", False, False),
)}


def strip_reasoning(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


class _UnitState(TypedDict, total=False):
    job: dict
    draft: str
    last_status: str
    calc_rounds: int
    calc_results: list
    answer: dict
    error_category: str
    steps: Annotated[list, operator.add]


class _PaperState(TypedDict, total=False):
    jobs: list
    results: Annotated[list, operator.add]


def _unit_graph(calls, variant, prepare_modules=False):
    def prepare(state):
        traces = calls.prepare_modules()
        return {"steps": [{"step": "module:" + trace["id"], "status": trace["status"]} for trace in traces]}

    async def direct(state):
        job = state["job"]
        result = await calls.final(prompts.fill(prompts.DIRECT, qid=job["qid"], qtype=job["qtype"]), "direct")
        return {"answer": result["answer"], "error_category": result["error_category"],
                "steps": [{"step": "direct", "error_category": result["error_category"]}]}

    async def solve(state):
        job, rounds = state["job"], state.get("calc_rounds", 0)
        tools = prompts.CALCULATOR if variant.calculator and rounds < MAX_CALC_ROUNDS else ""
        prompt = prompts.fill(prompts.SOLVE, qid=job["qid"], qtype=job["qtype"], tools=tools)
        if rounds:
            prompt += prompts.fill(prompts.CONTINUE, qid=job["qid"],
                                   more=prompts.MORE_CALC if rounds < MAX_CALC_ROUNDS else prompts.NO_MORE_CALC,
                                   draft=state["draft"], results=state["calc_results"][-1])
        result = await calls.text(prompt, f"solve-{rounds}")
        update = {"last_status": result["status"],
                  "steps": [{"step": f"solve-{rounds}", "status": result["status"], "error_category": result["error_category"]}]}
        text = strip_reasoning(result["text"])
        if result["status"] in {"success", "incomplete"} and text:
            update["draft"] = text
        if not text and not state.get("draft"):
            update["error_category"] = result["error_category"] or "empty_answer"
        return update

    def after_solve(state):
        if not state.get("draft"):
            return END
        if (variant.calculator and state["last_status"] == "success"
                and state.get("calc_rounds", 0) < MAX_CALC_ROUNDS and extract_blocks(state["draft"])):
            return "calculate"
        return "finalize"

    def calculate(state):
        return {"calc_rounds": state.get("calc_rounds", 0) + 1,
                "calc_results": [*state.get("calc_results", []), run_blocks(extract_blocks(state["draft"]))]}

    async def finalize(state):
        job, results = state["job"], state.get("calc_results", [])
        template = prompts.CHECK if variant.check else prompts.FORMAT
        prompt = prompts.fill(template, qid=job["qid"], qtype=job["qtype"],
                              calc_note=" (the calculator results below are exact)" if results else "",
                              draft=state["draft"], calc_section=prompts.calc_section(results))
        step = "check" if variant.check else "format"
        result = await calls.final(prompt, step)
        return {"answer": result["answer"], "error_category": result["error_category"],
                "steps": [{"step": step, "error_category": result["error_category"]}]}

    graph = StateGraph(_UnitState)
    entry = "prepare_modules" if prepare_modules else START
    if prepare_modules:
        graph.add_node("prepare_modules", prepare)
        graph.add_edge(START, "prepare_modules")
    if variant.direct:
        graph.add_node("direct", direct)
        graph.add_edge(entry, "direct")
        graph.add_edge("direct", END)
    else:
        graph.add_node("solve", solve)
        graph.add_node("calculate", calculate)
        graph.add_node("finalize", finalize)
        graph.add_edge(entry, "solve")
        graph.add_conditional_edges("solve", after_solve, ["calculate", "finalize", END])
        graph.add_edge("calculate", "solve")
        graph.add_edge("finalize", END)
    return graph.compile()


async def run_jobs(jobs, make_calls, variant, *, prepare_modules=False, max_concurrency=32):
    """Run every (model, question) job in parallel; returns one result per job, in job order."""
    async def unit(state):
        job = state["job"]
        out = await _unit_graph(make_calls(job), variant, prepare_modules).ainvoke({"job": job, "calc_rounds": 0, "calc_results": [], "steps": []})
        return {"results": [{"index": job["index"], "model": job["model"], "qid": job["qid"],
                             "answer": out.get("answer"),
                             "error_category": "" if out.get("answer") else (out.get("error_category") or "no_answer"),
                             "calc_rounds": out.get("calc_rounds", 0), "calc_results": out.get("calc_results", []),
                             "steps": out["steps"]}]}

    graph = StateGraph(_PaperState)
    graph.add_node("unit", unit)
    graph.add_conditional_edges(START, lambda state: [Send("unit", {"job": job}) for job in state["jobs"]], ["unit"])
    graph.add_edge("unit", END)
    indexed = [{**job, "index": index} for index, job in enumerate(jobs)]
    state = await graph.compile().ainvoke({"jobs": indexed, "results": []}, {"max_concurrency": max_concurrency})
    return sorted(state["results"], key=lambda item: item["index"])
