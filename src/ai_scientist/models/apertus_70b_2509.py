"""apertus-70b-2509: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="apertus-70b-2509", model_id="CSCS-Inference/swiss-ai/Apertus-70B-Instruct-2509",
    vision=False, context_tokens=64000,
    generation={"max_tokens": 16384, "temperature": 0.8, "top_p": 0.9},
    references=("https://huggingface.co/swiss-ai/Apertus-70B-Instruct-2509", "https://api.swissai.svc.cscs.ch/v1/models", "https://docs.cscs.ch/services/inference/api/#available-models-and-pricing",),
    note="Upstream recommended settings; deployment acceptance remains untested. Unspecified settings use provider defaults.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
