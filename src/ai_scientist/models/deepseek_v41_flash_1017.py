"""Dated DeepSeek release; never substitute the undated service silently."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="deepseek-v4.1-flash-1017",
    model_id="RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017",
    context_tokens=1048576, limits_checked="2026-10-31",
    references=("https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json",
                "https://api.swissai.svc.cscs.ch/v1/models"),
    note="Published text_config maximum is 1048576; deployment output limits remain server-validated. Vision is unverified; use literal text.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
