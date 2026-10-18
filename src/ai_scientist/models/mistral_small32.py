"""mistral-small-3.2: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="mistral-small-3.2", model_id="RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    vision=None, context_tokens=131072,
    generation={},
    references=("https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
