"""gpt-oss-120b: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="gpt-oss-120b", model_id="RCP-AIaaS/openai/gpt-oss-120b",
    vision=False, context_tokens=None,
    generation={"max_tokens": 16384, "reasoning_effort": "medium"},
    references=("https://huggingface.co/openai/gpt-oss-120b", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Upstream recommended settings; deployment acceptance remains untested. Unspecified settings use provider defaults.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
