"""apertus-v1.5-70b-thinking: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="apertus-v1.5-70b-thinking", model_id="CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking",
    vision=True, context_tokens=262144,
    generation={},
    references=("https://huggingface.co/swiss-ai/Apertus-v1.5-70B-thinking", "https://api.swissai.svc.cscs.ch/v1/models", "https://docs.cscs.ch/services/inference/api/#available-models-and-pricing",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
