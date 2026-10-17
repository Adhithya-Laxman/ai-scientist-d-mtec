"""glm-5.2: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="glm-5.2", model_id="CSCS-Inference/zai-org/GLM-5.2",
    vision=False, context_tokens=976000,
    generation={"max_tokens": 16384},
    references=("https://huggingface.co/zai-org/GLM-5.2", "https://api.swissai.svc.cscs.ch/v1/models", "https://docs.cscs.ch/services/inference/api/#available-models-and-pricing",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. max_tokens is an explicit client budget, not a claimed server ceiling.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
