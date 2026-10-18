"""apertus-meditronfo: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="apertus-meditronfo", model_id="RCP-AIaaS/EPFLiGHT/Apertus-70B-MeditronFO",
    vision=False, context_tokens=65536,
    generation={},
    references=("https://huggingface.co/EPFLiGHT/Apertus-70B-MeditronFO", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
