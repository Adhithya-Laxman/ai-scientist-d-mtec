"""Apertus research deployment; preserve its template/revision identity."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="apertus-v1.5-8b-tools-thinking",
    model_id="SwissAI-Research/swiss-ai/Apertus-v1.5-8B-tools-thinking",
    vision=True, context_tokens=262144, limits_checked="2026-10-31",
    references=("https://api.swissai.svc.cscs.ch/v1/models",
                "https://huggingface.co/swiss-ai/Apertus-v1.5-8B"),
    note="Catalogue advertises upstream Apertus v1.5 and --max-model-len 262144. Deployment/template variants stay distinct; remote tokenization and recorded request fallbacks verify serving behavior.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
