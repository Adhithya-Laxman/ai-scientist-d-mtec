"""Whole-paper, single-request baseline with no external context or tools."""

NAME = "baseline-v1"
PROMPT = """Solve every problem in the supplied question paper.
Keep the original problem numbering, order, and language.
Give a complete worked solution, including the calculations and explanations
needed for partial-credit grading, and clearly mark each final answer.
If something is unreadable or cannot be solved, say so explicitly.
Use only the supplied paper; no external sources or tools are available.
Return your solutions in Markdown."""


def build_request(model, prepared_paper):
    return model.build_request(prepared_paper, PROMPT)
