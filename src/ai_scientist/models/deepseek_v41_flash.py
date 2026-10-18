"""deepseek-v4.1-flash: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="deepseek-v4.1-flash", model_id="RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash",
    vision=None, context_tokens=1048576, published_output_tokens=393216,
    generation={},
    references=("https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
