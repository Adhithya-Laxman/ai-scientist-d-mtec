"""medgemma-27b-text: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="medgemma-27b-text", model_id="RCP-AIaaS/google/medgemma-27b-text-it",
    vision=False, context_tokens=131072, published_output_tokens=8192,
    generation={},
    references=("https://huggingface.co/google/medgemma-27b-text-it", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
