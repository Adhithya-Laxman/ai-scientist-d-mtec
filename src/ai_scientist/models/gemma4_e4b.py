"""gemma4-e4b: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="gemma4-e4b", model_id="SwissAI-Research/google/gemma-4-E4B-it",
    vision=None, context_tokens=None,
    generation={"max_tokens": 16384, "temperature": 1, "top_p": 0.95, "top_k": 64},
    references=("https://huggingface.co/google/gemma-4-E4B-it", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Upstream recommended settings; deployment acceptance remains untested. Unspecified settings use provider defaults.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
