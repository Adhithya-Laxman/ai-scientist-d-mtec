"""Reviewed chat adapters; each execution freezes its own selection."""

from ai_scientist import PipelineError
from . import (
    qwen3_8b,
    qwen3_8_27b,
    gemma4_e4b,
    gemma4_31b,
    kimi_k27,
    nemotron3_super,
    apertus_70b_2509,
    apertus_8b_2509,
    apertus_v15_70b,
    apertus_v15_70b_thinking,
    apertus_v15_8b,
    apertus_v15_8b_thinking,
    glm52,
    glm53,
    apertus_meditronfo,
    meditron3_70b,
    meditron_chuv,
    qwen35_397b,
    qwen36_35b,
    deepseek_v41_flash,
    medgemma_27b,
    mistral_small32,
    gpt_oss_120b,
    glm53_flash,
    apertus_v15_8b_dspark,
    apertus_v15_8b_issue_fix,
    apertus_v15_8b_fixed,
    apertus_v15_8b_tools_thinking,
    apertus_v15_8b_dprime,
    apertus_v15_70b_issue_fix,
    apertus_v15_70b_fixed,
    deepseek_v41_flash_1017,
)

_MODULES = (
    qwen3_8b,
    qwen3_8_27b,
    gemma4_e4b,
    gemma4_31b,
    kimi_k27,
    nemotron3_super,
    apertus_70b_2509,
    apertus_8b_2509,
    apertus_v15_70b,
    apertus_v15_70b_thinking,
    apertus_v15_8b,
    apertus_v15_8b_thinking,
    glm52,
    glm53,
    apertus_meditronfo,
    meditron3_70b,
    meditron_chuv,
    qwen35_397b,
    qwen36_35b,
    deepseek_v41_flash,
    medgemma_27b,
    mistral_small32,
    gpt_oss_120b,
    glm53_flash,
    apertus_v15_8b_dspark,
    apertus_v15_8b_issue_fix,
    apertus_v15_8b_fixed,
    apertus_v15_8b_tools_thinking,
    apertus_v15_8b_dprime,
    apertus_v15_70b_issue_fix,
    apertus_v15_70b_fixed,
    deepseek_v41_flash_1017,
)
MODELS = {module.MODEL.key: module for module in _MODULES}


def get_model(key):
    try:
        return MODELS[key]
    except KeyError:
        raise PipelineError("Unknown model key; use the models command to list choices.") from None


def select_models(keys):
    if keys == ["all"]:
        return list(MODELS.values())
    if not keys or "all" in keys:
        raise PipelineError("Select named models or all, not a mixture.")
    return list(dict.fromkeys(get_model(key) for key in keys))
