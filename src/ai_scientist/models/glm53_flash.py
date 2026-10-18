"""glm-5.3-flash: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="glm-5.3-flash", model_id="RCP-AIaaS/zai-org/GLM-5.3-Flash",
    vision=None, context_tokens=1048576,
    generation={},
    references=("https://huggingface.co/zai-org/GLM-5.3-Flash", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
