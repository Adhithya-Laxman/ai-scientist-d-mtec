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

## Image support and current setup

Qwen3-8B is a text model. [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
is a native vision-language model; the exact version matters.

`setup --models all --output data/deployment_limits.all.json` now creates 24
profiles and a companion `.evidence.json`. Three have enough published launch
metadata for automatic verification. The other 21 remain `verified: false`,
with unknown output limits, no fabricated tokenizer paths and a recorded reason.
Their populated context fields describe published capabilities; they are not
verified runtime budgets. Existing limits files are never overwritten.

In the table, **yes** means documented deployed support or a reviewed research
launch using the native VLM without a language-only override. **Native only**
means the upstream config contains a vision encoder but the provider's enabled
modalities have not been established. CSCS values come from its
[deployment table](https://docs.cscs.ch/services/inference/api/#available-models-and-pricing);
upstream values come from the exact model configs linked below.

| Menu | Key | Images | Known context tokens | Local profile |
|---:|---|---|---:|---|
| 1 | qwen3-8b | No | 32768 deployment | Verified, text only |
| 2 | qwen3.8-27b | Yes | 262144 deployment | Verified, images counted locally |
| 3 | gemma4-e4b | Yes | 131072 deployment | Verified, images counted locally |
| 4 | gemma4-31b | Yes | 262144 CSCS | Unverified |
| 5 | kimi-k2.7-code | Yes | 262144 CSCS | Unverified |
| 6 | nemotron3-super | No | 262144 CSCS | Unverified |
| 7 | apertus-70b-2509 | No | 64000 CSCS | Unverified |
| 8 | apertus-8b-2509 | No | 32768 CSCS | Unverified |
| 9 | apertus-v1.5-70b | Yes | 262144 CSCS | Unverified; upstream assets gated |
| 10 | apertus-v1.5-70b-thinking | Yes | 262144 CSCS | Unverified; upstream assets gated |
| 11 | apertus-v1.5-8b | Yes | 262144 CSCS | Unverified; upstream assets gated |
| 12 | apertus-v1.5-8b-thinking | Yes | 262144 CSCS | Unverified; upstream assets gated |
| 13 | glm-5.2 | No | 976000 CSCS | Unverified |
| 14 | glm-5.3 | No | 1048576 upstream | Unverified |
| 15 | apertus-meditronfo | No | 65536 upstream | Unverified |
| 16 | meditron3-70b | Unresolved | Unverified | Unverified; redirected/gated upstream |
| 17 | meditron-chuv-dpo | Unresolved | Unverified | Unverified; exact ID redirects to another name |
| 18 | qwen3.5-397b | Native only | 262144 upstream | Unverified |
| 19 | qwen3.6-35b | Native only | 262144 upstream | Unverified |
| 20 | deepseek-v4.1-flash | Native only | 1048576 upstream | Unverified |
| 21 | medgemma-27b-text | No | Unverified deployment | Unverified; upstream assets gated |
| 22 | mistral-small-3.2 | Native only | 131072 upstream | Unverified |
| 23 | gpt-oss-120b | No | 131072 upstream | Unverified |
| 24 | glm-5.3-flash | Native only | 1048576 upstream | Unverified |

Native image support for the RCP profiles was checked in their exact upstream
configs: [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json),
[Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json),
[DeepSeek V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json),
[Mistral Small 3.2](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/main/config.json),
and [GLM 5.3 Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json).
[GLM 5.3](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) and
[Apertus MeditronFO](https://huggingface.co/EPFLiGHT/Apertus-70B-MeditronFO/blob/main/config.json)
are text architectures.

For the next visual-paper pilot, choose **2 / qwen3.8-27b** as both classifier
and solver, with `data/deployment_limits.all.json`, in a fresh wizard session.
**3 / gemma4-e4b** is another locally configured image option. Neither new
profile has been inference-tested; metadata and local synthetic preprocessing
are distinct from endpoint compatibility or answer quality.

The reviewed Qwen3.8 revision is `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`;
the Gemma E4B revision is `ee0ef6023621cff504d758262d4e04895a5af4a2`.
Setup compares every routed replica's launch flags, requires the pinned upstream
revision to predate each launch, rejects preprocessing/template/generation
overrides, and checks local text and generated-image counting. Gemma's default
context is derived from its pinned text config when the launch omits
`--max-model-len`, following vLLM's documented default. No separate
`max_new_tokens` is present in these generation configs, so maximum output is
bounded by deployment context minus actual input tokens. These are shared
input/output limits, not independent output guarantees.

The project-local `vision` extra supplies Transformers, CPU-capable PyTorch and
Torchvision for processors, without model weights or local model inference.
Image verification is withheld when these dependencies are unavailable.

Validation on 2026-10-18: 58 synthetic unit/integration tests passed. A separate
generated two-page visual PDF passed prepare/approve, real local processor
counting, budgeting and sequential CSV preservation through the shared runner
with mocked HTTP responses. Qwen3.8 counted 7734 input tokens and reserved
254410 output tokens; Gemma E4B counted 630 and reserved 130442 respectively.
Both pages were retained for both models. Qwen3-8B was blocked as text-only and
Gemma 31B as unverified. This checked request construction, not model answers;
it issued zero external inference requests. Operational evidence is local at
`results/model-profile-setup-validation.json`.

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
