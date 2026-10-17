"""nemotron3-super: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="nemotron3-super", model_id="CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    vision=False, context_tokens=262144,
    generation={"max_tokens": 16384, "temperature": 1, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": True}},
    references=("https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "https://api.swissai.svc.cscs.ch/v1/models", "https://docs.cscs.ch/services/inference/api/#available-models-and-pricing",),
    note="Upstream recommended settings; deployment acceptance remains untested. Unspecified settings use provider defaults.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
