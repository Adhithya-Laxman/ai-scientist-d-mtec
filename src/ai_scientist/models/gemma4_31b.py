"""gemma4-31b: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="gemma4-31b", model_id="CSCS-Inference/google/gemma-4-31B-it",
    vision=True, context_tokens=262144,
    generation={"max_tokens": 16384, "temperature": 1, "top_p": 0.95, "top_k": 64},
    references=("https://huggingface.co/google/gemma-4-31B-it", "https://api.swissai.svc.cscs.ch/v1/models", "https://docs.cscs.ch/services/inference/api/#available-models-and-pricing",),
    note="Upstream recommended settings; deployment acceptance remains untested. Unspecified settings use provider defaults.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
