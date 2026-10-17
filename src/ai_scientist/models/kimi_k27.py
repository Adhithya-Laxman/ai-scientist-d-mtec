"""kimi-k2.7-code: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="kimi-k2.7-code", model_id="CSCS-Inference/moonshotai/Kimi-K2.7-Code",
    vision=True, context_tokens=262144,
    generation={"max_tokens": 16384, "temperature": 1, "top_p": 0.95},
    references=("https://huggingface.co/moonshotai/Kimi-K2.7-Code", "https://api.swissai.svc.cscs.ch/v1/models", "https://docs.cscs.ch/services/inference/api/#available-models-and-pricing",),
    note="Upstream recommended settings; deployment acceptance remains untested. Unspecified settings use provider defaults.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
