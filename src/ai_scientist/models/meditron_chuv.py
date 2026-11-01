"""meditron-chuv-dpo: settings and wire-format construction only."""

from .common import ModelSpec, build_payload

MODEL = ModelSpec(
    key="meditron-chuv-dpo", model_id="RCP-AIaaS/OpenMeditron/meditron-CHUV-dpo",
    vision=False, context_tokens=131072,
    generation={},
    references=("https://huggingface.co/OpenMeditron/meditron-CHUV-dpo/resolve/main/config.json", "https://api.swissai.svc.cscs.ch/v1/models",),
    note="Sampling/reasoning use provider defaults; no undocumented options are guessed. Published capabilities do not verify deployment limits; the runner requires verified deployment settings.",
)


def build_request(prepared_paper, prompt) -> dict:
    return build_payload(MODEL, prepared_paper, prompt)
