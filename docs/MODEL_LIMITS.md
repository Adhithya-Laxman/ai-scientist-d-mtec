# Published capabilities and deployment verification

Checked 2026-10-18 using Context7 for serving/tokenizer semantics and primary
provider/model documentation for model facts. That public metadata research
used no inference, keys or exam data. A separate authorized live synthetic Qwen
workflow test is recorded in the walkthrough/README. Published capabilities
alone are not authorization for data processing or proof of endpoint behavior.

The registry's `context_tokens` describes a published capability. Runtime
preflight separately requires explicit verified **deployment** context/output
limits and matching local tokenizer/processor assets. It never infers a
deployment cap from a model's architecture or from a sample `max_tokens` value.
`config/deployment_limits.example.json` is intentionally disabled until its
missing settings have been verified. Example budgets are not hard limits.

## Reviewed Qwen3-8B bootstrap

`ai-scientist setup --models qwen3-8b` verifies the exact public deployment in
`https://api.swissai.svc.cscs.ch/v1/models`. On 2026-10-18 its vLLM launch
advertised `--model Qwen/Qwen3-8B --max-model-len 32768`, without tokenizer,
chat-template or generation overrides. The reviewed upstream revision is
`b968826d9c46dd6066d109eabc6255188de91218`, last modified before that deployment
started. Setup rejects changed revisions/unknown launch flags.

The pinned generation config has no `max_new_tokens`. vLLM bounds generation by
remaining context and any explicit generation cap, so the profile's 32768
output ceiling is a context-derived bound; each request reserves its exact
input first. It is not a claim that a nonempty request can generate 32768
tokens. Public tokenizer files are checked on synthetic text without weights
or inference. Limits and evidence remain local/gitignored.

Sources: [public catalog](https://api.swissai.svc.cscs.ch/v1/models),
[pinned generation config](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/generation_config.json),
[vLLM output budgeting](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/utils/api_utils.py),
[vLLM generation configuration](https://docs.vllm.ai/en/stable/api/vllm/config/model/).

## CSCS-published deployment context sizes

Source: [CSCS model table](https://docs.cscs.ch/services/inference/api/#available-models-and-pricing).
These apply to the named CSCS deployments; routing/enabled capabilities must
still match the Swiss AI gateway. The guide's 16,384 output-token setting is a
recommended coding-agent default, not proof of a model's maximum output cap.

| Model/profile | Context tokens |
|---|---:|
| Gemma 4 31B | 262144 |
| Kimi K2.7 Code | 262144 |
| Nemotron 3 Super | 262144 |
| Apertus 70B 2509 | 64000 |
| Apertus 8B 2509 | 32768 |
| Apertus v1.5 70B, 70B thinking, 8B, 8B thinking | 262144 each |
| GLM 5.2 | 976000 |

## Upstream model information

These are not verified Swiss AI/RCP deployment limits. Native vision support
does not prove that vision is enabled in the served deployment.

| Exact model | Published context information | Output information |
|---|---:|---|
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 32768 native; extension needs serving configuration | No separate hard output cap established |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 262144 native | Example/recommended budgets are not caps |
| [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) | 262144 native | 32768/81920 recommendations, not hard caps |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 262144 native | 32768/81920 recommendations, not hard caps |
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json) | 131072 configured | No separate hard cap established |
| [GLM 5.3](https://huggingface.co/zai-org/GLM-5.3/raw/main/config.json) | 1048576 configured | Author service advertises 128K; verify deployment |
| [GLM 5.3 Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json) | 1048576 configured | Author service advertises 128K; verify deployment |
| [DeepSeek V4.1 Flash](https://api-docs.deepseek.com/api/list-models/) | 1048576 author service | 393216 author-service output cap; verify deployment |
| [Apertus MeditronFO](https://huggingface.co/EPFLiGHT/Apertus-70B-MeditronFO/blob/main/config.json) | 65536 configured | No separate hard cap established |
| [Meditron3-70B](https://huggingface.co/OpenMeditron/Meditron3-70B) | Unverified; redirected model config is gated | Unverified |
| [meditron-CHUV-dpo](https://huggingface.co/OpenMeditron/meditron-CHUV-dpo) | Exact ID unresolved; no alias substituted | Unverified |
| [MedGemma 27B text](https://huggingface.co/google/medgemma-27b-text-it) | Card gives 128K input/long-context capability, not a verified deployment ceiling | 8192 published output tokens |
| [Mistral Small 3.2](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/main/config.json) | 131072 configured | No separate hard cap established |
| [GPT OSS 120B](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json) | 131072 released configuration | No separate hard cap established |

Nemotron's upstream card supports up to 1M tokens, while CSCS publishes 262144
for its deployment. [NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16).
This is why capability and deployment limits remain separate.

Runtime counts the actual request's chat template locally, including its
generation prefix and configured thinking options. Image token counting also
requires a verified matching processor/preprocessing setup. No inference-time
tokenizer/model downloads, remote code execution, heuristic page-to-token conversion, silent
truncation, automatic question splitting, or continuation requests occur.
Unknown limits/assets produce an explicit blocked job without an API request.
The chosen budget and tokenizer asset fingerprints are frozen in run config;
changed budgets require a new run. Maximal output allocation does not guarantee
that a model will produce a complete or correct answer.

References: [vLLM engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/),
[Qwen context configuration](https://github.com/QwenLM/Qwen3/blob/main/docs/source/deployment/vllm.md),
[Transformers chat templates](https://huggingface.co/docs/transformers/chat_templating).
