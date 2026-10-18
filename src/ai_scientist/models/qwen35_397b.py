"""qwen3.5-397b: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="qwen3.5-397b", model_id="RCP-AIaaS/Qwen/Qwen3.5-397B-A17B",
    vision=None, context_tokens=262144,
    generation={},
    references=("https://huggingface.co/Qwen/Qwen3.5-397B-A17B", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
