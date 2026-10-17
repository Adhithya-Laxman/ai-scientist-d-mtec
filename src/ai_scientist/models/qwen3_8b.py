"""Qwen3-8B, native thinking preset from its model card."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="qwen3-8b", model_id="SwissAI-Research/Qwen/Qwen3-8B",
    vision=False, context_tokens=32768,
    generation={"max_tokens": 16384, "temperature": 0.6, "top_p": 0.95,
                "top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
    references=("https://huggingface.co/Qwen/Qwen3-8B#best-practices",),
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
