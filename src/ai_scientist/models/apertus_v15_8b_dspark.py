"""Exact research checkpoint; deployment context is smaller than the base model."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="apertus-v1.5-8b-dspark-e10-k3",
    model_id="SwissAI-Research/swiss-ai/Apertus-v1.5-8B-dspark-e10-k3",
    context_tokens=32768, limits_checked="2026-10-31",
    references=("https://api.swissai.svc.cscs.ch/v1/models",),
    note="Deployment advertises --max-model-len 32768. Vision is unverified for this modified checkpoint; use literal text. Exact remote tokenization is required to verify the served budget.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
