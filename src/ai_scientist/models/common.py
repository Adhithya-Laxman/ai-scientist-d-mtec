"""Shared wire format for the OpenAI-compatible Swiss AI gateway."""

import base64
from copy import deepcopy
from dataclasses import dataclass, field, replace

from ai_scientist.documents import PreparedPaper


class UnsupportedInput(ValueError):
    """The model cannot faithfully consume this approved input mode."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str
    vision: bool | None = None
    context_tokens: int | None = None
    published_output_tokens: int | None = None
    limits_checked: str = "2026-10-18"
    generation: dict = field(default_factory=dict)
    references: tuple[str, ...] = ()
    note: str = "Unspecified sampling settings use provider defaults; live compatibility untested."


def select_input(spec: ModelSpec, paper: PreparedPaper) -> PreparedPaper:
    if paper.mode == "dual":
        return replace(paper, mode="images" if spec.vision is True and paper.images else "markdown")
    return paper


def build_payload(spec: ModelSpec, paper: PreparedPaper, prompt: str) -> dict:
    paper = select_input(spec, paper)
    if paper.mode == "markdown" and paper.markdown.strip():
        content = f"{prompt}\n\n{paper.markdown}"
    elif paper.mode == "images" and paper.images and spec.vision is True:
        image_data = paper.image_data or tuple(path.read_bytes() for path in paper.images)
        content = [
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
            }} for data in image_data
        ]
        content.append({"type": "text", "text": prompt + ("\n\n" + paper.markdown if paper.markdown else "")})
    else:
        raise UnsupportedInput("This input mode is unsupported.")
    return {
        "model": spec.model_id,
        "messages": [{"role": "user", "content": content}],
        "stream": False,
        **deepcopy(spec.generation),
    }
