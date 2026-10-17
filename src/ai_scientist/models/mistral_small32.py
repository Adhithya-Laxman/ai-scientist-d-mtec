"""mistral-small-3.2: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="mistral-small-3.2", model_id="RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    vision=None, context_tokens=None,
    generation={"max_tokens": 16384},
    references=("https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. max_tokens is an explicit client budget, not a claimed server ceiling.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
