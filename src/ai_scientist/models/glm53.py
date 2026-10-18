"""glm-5.3: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="glm-5.3", model_id="CSCS-Inference/zai-org/GLM-5.3",
    vision=False, context_tokens=1048576,
    generation={},
    references=("https://huggingface.co/zai-org/GLM-5.3", "https://api.swissai.svc.cscs.ch/v1/models", "https://docs.cscs.ch/services/inference/api/#available-models-and-pricing",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
