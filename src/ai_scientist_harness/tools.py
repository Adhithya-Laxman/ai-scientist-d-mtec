"""Shared tool interface for the solver loop.

Models reach tools by writing fenced blocks in their draft, for example ```calc,
because the chat deployments are not assumed to support native tool calling. The
loop extracts the blocks for each enabled tool, runs the tool locally and returns
the output in the next solver prompt.

A tool is any object with ``name``, ``fence``, ``instructions`` and
``run(requests, job) -> ToolOutput`` (async or plain). ``requests`` holds the block
bodies of one draft. Web search and RAG add themselves to ``REGISTRY`` and return
``passages``; the loop numbers their sources [S1], [S2], ... once per question.
A tool only ever sees question-side input, never references or rubrics.
"""

from dataclasses import dataclass, field
import inspect
import re

from . import prompts
from .calculation_tools import extract_blocks, run_blocks


@dataclass(frozen=True)
class Passage:
    """One retrieved passage. ``source`` follows ``source_problem``."""
    text: str
    source: dict


@dataclass(frozen=True)
class ToolOutput:
    text: str = ""
    passages: tuple = field(default_factory=tuple)


def source_problem(source):
    """Return why a source record is unusable, or "" when it is valid.

    web: {"kind": "web", "url": ..., "date": ..., "title": optional}
    rag: {"kind": "rag", "document": ..., "page": int >= 1, "version": optional}
    """
    if not isinstance(source, dict):
        return "not_a_record"
    if source.get("kind") == "web":
        return "" if _text(source.get("url")) and _text(source.get("date")) else "web_needs_url_and_date"
    if source.get("kind") == "rag":
        page = source.get("page")
        valid = _text(source.get("document")) and type(page) is int and page >= 1
        return "" if valid else "rag_needs_document_and_page"
    return "unknown_kind"


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _identity(source):
    if source["kind"] == "web":
        return ("web", source["url"].strip())
    return ("rag", source["document"].strip(), source.get("version"), source["page"])


def add_source(ledger, source):
    """Add a valid source to a question's ledger; returns its ID, or None if invalid."""
    if source_problem(source):
        return None
    for known in ledger:
        if _identity(known) == _identity(source):
            return known["source_id"]
    source_id = f"S{len(ledger) + 1}"
    ledger.append({**source, "source_id": source_id})
    return source_id


class CalculationTools:
    name = "calculator"
    fence = "calc"
    instructions = prompts.CALCULATOR

    def run(self, requests, job):
        return ToolOutput(text=run_blocks(requests, job.get('_calculator_variables')))


Calculator = CalculationTools  # Preserve the registered tool ID and existing callers.
REGISTRY = {"calculator": CalculationTools()}


def requests_in(text, tools):
    """Tool requests in a draft, as [(tool, [block bodies])], in tool order."""
    found = []
    for tool in tools:
        blocks = extract_blocks(text) if tool.fence == "calc" else [
            block.strip() for block in re.findall(rf"```{re.escape(tool.fence)}[ \t]*\r?\n(.*?)```", text or "", re.DOTALL)]
        if blocks:
            found.append((tool, blocks))
    return found


async def run_requests(found, job, ledger):
    """Run the tools; a failing tool is reported to the solver, never raised.

    Returns the result text and a list of operational problems for the trace.
    """
    sections, problems = [], []
    for tool, blocks in found:
        try:
            output = tool.run(blocks, job)
            if inspect.isawaitable(output):
                output = await output
        except Exception as error:  # one broken tool must not lose the question
            problems.append(f"{tool.name}:{type(error).__name__}")
            sections.append((tool, f"{tool.name} failed; continue without this result."))
            continue
        lines = [output.text] if output.text else []
        for passage in output.passages:
            source_id = add_source(ledger, passage.source)
            if source_id is None:
                problems.append(f"{tool.name}:{source_problem(passage.source)}")
            else:
                lines.append(f"[{source_id}] {passage.text}")
        sections.append((tool, "\n".join(lines) or f"{tool.name} returned nothing."))
    if len(sections) == 1:
        return sections[0][1], problems
    return "\n\n".join(f"{tool.name}:\n{text}" for tool, text in sections), problems
