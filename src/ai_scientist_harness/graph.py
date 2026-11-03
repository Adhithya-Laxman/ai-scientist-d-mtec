"""LangGraph orchestration: one branch per (model, question), each running

    solve <-> calculate / web_search (bounded)  ->  check or format  ->  structured answer

The graph never performs I/O itself. ``make_calls(job)`` supplies coroutines
bound to that model and question's pages:

* ``text(prompt, step)``  -> {"status", "text", "error_category"}
* ``final(prompt, step)`` -> {"answer": dict | None, "error_category"}
* ``search(queries)``     -> formatted results string

so all transport, budgets, retries and persistence stay in the shared runner.
"""

from dataclasses import dataclass
import operator
import re
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import prompts
from .calculator import extract_blocks as extract_calc_blocks, run_blocks as run_calc_blocks
from .web_search import extract_blocks as extract_search_blocks

MAX_CALC_ROUNDS = 3
MAX_SEARCH_ROUNDS = 2


@dataclass(frozen=True)
class Variant:
    name: str
    calculator: bool
    check: bool
    websearch: bool = False

    @property
    def direct(self):
        # Without calculator, web search, or check, question-wise solving is a single structured call.
        return not self.calculator and not self.check and not self.websearch


VARIANTS = {variant.name: variant for variant in (
    Variant("harness-v1", True, True, False),
    Variant("harness-v1-nocalc", False, True, False),
    Variant("harness-v1-nocheck", True, False, False),
    Variant("harness-v1-splitonly", False, False, False),
    Variant("harness-v2", True, True, True),
    Variant("harness-v2-nocalc", False, True, True),
    Variant("harness-v2-nocheck", True, False, True),
    Variant("harness-v2-searchonly", False, False, True),
)}


def strip_reasoning(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


class _UnitState(TypedDict, total=False):
    job: dict
    draft: str
    last_status: str
    calc_rounds: int
    calc_results: list
    search_rounds: int
    search_results: list
    answer: dict
    error_category: str
    steps: Annotated[list, operator.add]


class _PaperState(TypedDict, total=False):
    jobs: list
    results: Annotated[list, operator.add]


def _unit_graph(calls, variant):
    async def direct(state):
        job = state["job"]
        result = await calls.final(prompts.fill(prompts.DIRECT, qid=job["qid"], qtype=job["qtype"]), "direct")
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

        prompt = prompts.fill(prompts.SOLVE, qid=job["qid"], qtype=job["qtype"], tools="".join(tools))
        if total_rounds:
            sections = []
            calc_res = state.get("calc_results", [])
            if calc_res:
                sections.append("Exact calculator results for the calc blocks in that draft:\n<<<RESULTS\n"
                                + calc_res[-1] + "\nRESULTS>>>")
            search_res = state.get("search_results", [])
            if search_res:
                sections.append("Relevant web search results for the search blocks in that draft:\n<<<SEARCH_RESULTS\n"
                                + search_res[-1] + "\nSEARCH_RESULTS>>>")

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
        return {"calc_rounds": state.get("calc_rounds", 0) + 1,
                "calc_results": [*state.get("calc_results", []), run_calc_blocks(extract_calc_blocks(state["draft"]))]}

    async def search(state):
        queries = extract_search_blocks(state["draft"])
        results_text = await calls.search(queries)
        return {"search_rounds": state.get("search_rounds", 0) + 1,
                "search_results": [*state.get("search_results", []), results_text]}

    async def finalize(state):
        job = state["job"]
        calc_res = state.get("calc_results", [])
        search_res = state.get("search_results", [])
        template = prompts.CHECK if variant.check else prompts.FORMAT
        calc_note = " (the calculator results below are exact)" if calc_res else ""
        search_note = " (cite relevant web sources with URL and date)" if search_res else ""
        prompt = prompts.fill(template, qid=job["qid"], qtype=job["qtype"],
                              calc_note=calc_note,
                              search_note=search_note,
                              draft=state["draft"],
                              calc_section=prompts.calc_section(calc_res),
                              search_section=prompts.search_section(search_res))
        step = "check" if variant.check else "format"
        result = await calls.final(prompt, step)
        return {"answer": result["answer"], "error_category": result["error_category"],
                "steps": [{"step": step, "error_category": result["error_category"]}]}

    graph = StateGraph(_UnitState)
    if variant.direct:
        graph.add_node("direct", direct)
        graph.add_edge(START, "direct")
        graph.add_edge("direct", END)
    else:
        graph.add_node("solve", solve)
        graph.add_node("calculate", calculate)
        graph.add_node("search", search)
        graph.add_node("finalize", finalize)
        graph.add_edge(START, "solve")
        graph.add_conditional_edges("solve", after_solve, ["search", "calculate", "finalize", END])
        graph.add_edge("calculate", "solve")
        graph.add_edge("search", "solve")
        graph.add_edge("finalize", END)
    return graph.compile()


async def run_jobs(jobs, make_calls, variant):
    """Run every (model, question) job in parallel; returns one result per job, in job order."""
    async def unit(state):
        job = state["job"]
        out = await _unit_graph(make_calls(job), variant).ainvoke({
            "job": job, "calc_rounds": 0, "calc_results": [],
            "search_rounds": 0, "search_results": [], "steps": [],
        })
        return {"results": [{"index": job["index"], "model": job["model"], "qid": job["qid"],
                             "answer": out.get("answer"),
                             "error_category": "" if out.get("answer") else (out.get("error_category") or "no_answer"),
                             "calc_rounds": out.get("calc_rounds", 0), "calc_results": out.get("calc_results", []),
                             "search_rounds": out.get("search_rounds", 0), "search_results": out.get("search_results", []),
                             "steps": out["steps"]}]}

    graph = StateGraph(_PaperState)
    graph.add_node("unit", unit)
    graph.add_conditional_edges(START, lambda state: [Send("unit", {"job": job}) for job in state["jobs"]], ["unit"])
    graph.add_edge("unit", END)
    indexed = [{**job, "index": index} for index, job in enumerate(jobs)]
    state = await graph.compile().ainvoke({"jobs": indexed, "results": []})
    return sorted(state["results"], key=lambda item: item["index"])
