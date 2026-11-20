# Course RAG harness

`course-rag-v2` adds frozen course evidence to question-wise solving. The
calculator and web-search implementations remain separate. The existing shared
runner owns all Swiss AI requests, retries, model adapters and durable responses;
the scoring toolkit validates and compiles marks after solving.

## Stack and data flow

```mermaid
flowchart TD
    C[Matching course materials] --> P[Local conversion: layout text, OCR, page images]
    P --> T[Swiss AI Qwen3-Embedding-8B text vectors]
    P --> V[Local Qwen3-VL-Embedding-2B image vectors]
    T --> D[(Local Qdrant: separate text and visual collections)]
    V --> D
    Q[Question-only paper] --> U[Question mapping and target query preparation]
    U --> R[BM25 + dense text + text-to-image retrieval]
    D --> R
    R --> F[Reciprocal rank fusion and reranking]
    F --> E[Freeze evidence once per question]
    E --> S[Same evidence supplied to all selected solvers]
    S --> G[Separate grading with frozen baseline guide]
    G --> O[Scores, paired comparisons, traces and timings]
```

Text embeddings use `RCP-AIaaS/Qwen/Qwen3-Embedding-8B` through the approved Swiss
AI endpoint. Both passages and question queries use that model. Image embeddings
stay local, using the pinned public `Qwen/Qwen3-VL-Embedding-2B` revision and
last-token pooling. Text and visual vectors have separate collections and
matching query encoders; rankings are combined, never unlike vectors.

The first request tries `RCP-AIaaS/Qwen/Qwen3-Reranker-8B` on `/rerank`. Synthetic
live probes on 2026-11-04 returned HTTP 404 for that route. The implemented
fallback uses the approved Qwen3.8-27B chat adapter to rank candidate passages.
If that also fails, fused retrieval ordering is retained. Private evidence
records contain the actual reranker and fallback labels.

The `reject-zero-reranker-v1` policy removes text passages explicitly scored zero
by a successful reranker. It records scores and rejected chunk IDs; all rejected
candidates yield `no_matches` and question-only input. The policy is part of the
retrieval identity, so older selected-context caches cannot bypass it. Positive
scores are not calibrated probabilities: stronger thresholds require development
validation. Unscored image candidates and RRF fallback remain explicitly unverified.

## Preprocessing and reuse

The one-paper wrapper derives the course from the selected baseline paper. It
selects PDF, PPTX, DOCX, Markdown and text files only beneath that course's
`data/organized/context/` directory. It excludes filenames suggesting exams,
solutions, answers or rubrics, and exact hashes of baseline questions and
references. It writes an explicit ignored source manifest before indexing.

These checks do not certify answer-free content or detect near-duplicate worked
solutions. Keep evaluation answers outside course materials. Course material is
labelled untrusted reference content in solver requests. No cloud tracing is
allowed; LangSmith/LangChain tracing environment switches block execution.

Preparation preserves layout text and overlapping chunks. PDF/slides retain
page images; optional local OCR is marked unverified. Complex DOCX and PPTX use
LibreOffice. Plain unpaginated documents use document locators. Original sources,
converted assets, indexes and evidence are hashed and remain ignored.

There are two caches:

1. Course conversion and embeddings are prepared once per source/encoder version.
   An index lock prevents simultaneous publication. Cached embedding responses and
   per-image vectors survive interrupted publication. Changed inputs require a
   new index; completed indexes verify source/artifact integrity before reuse.
2. Target-question query preparation and retrieval are cached per question,
   corpus and retrieval configuration, shared across solver models. Query
   extraction is an unverified question-only LLM transformation, with a recorded
   question-packet fallback. No answer key or grading rules enter retrieval.

Solving reads frozen evidence. It does not re-embed lecture slides for every
model or question. Repeating a completed run with `--resume` reuses solver and
grading checkpoints too. Source integrity checks still read hashes. The local
visual encoder loads lazily only when missing visual embeddings are needed.
The one-paper wrapper shares that encoder between course indexing and question
preparation, so it does not retain two copies of the model in Docker memory.

Text embedding requests contain up to 1,024 missing chunks for the current
course or paper, rather than eight. Existing eight-input response checkpoints
are reused first. HTTP 400, 413 or 422 rejection splits a batch into smaller
requests; exhausted HTTP 502/504 attempts also split. A rejected single input
remains an explicit failure. Transient errors retain the shared scheduler and
bounded retries. Query-vector database
writes remain limited to 64 points even when one embedding request is larger.
Content-free logs record accepted input counts and any batch splits.

Live synthetic calibration on 2026-11-04 accepted 2,049 short inputs per request,
but a full-size 2,049-input batch returned HTTP 502 after 85.76 seconds. With
240-word inputs and full 4,096-dimensional vectors, 512 inputs succeeded in
33.70 seconds and 1,024 in 45.80 seconds. The default uses this largest verified
full-size batch. Swiss AI publishes no input-count ceiling in its embedding
schema, so this is not a claim of an absolute maximum. The deployed model reported a 40,960-token context
limit per input when rejecting an oversized synthetic input; the
[model configuration](https://huggingface.co/Qwen/Qwen3-Embedding-8B/blob/main/config.json)
also declares 40,960 positions. This is distinct from the model card's advertised
32K sequence length. Retrieval chunks retain their layout and 240-word target;
batching changes neither the text nor the model/dimensionality of saved vectors.

## Docker: one complete paper

The GPU override adds CUDA PyTorch and NVIDIA GPU access. Local image and visual
query encoding require CUDA and stop if it is unavailable; there is no CPU
fallback. Text embeddings run through the approved Swiss AI service. Dependencies
are locked in `uv.lock`; Qdrant exposes no public port. Allow about 4 GB for the
public encoder weights plus image, conversion and container caches.

On this Linux machine, use the native Engine with `--context default`. The
Desktop VM and native Engine have separate Qdrant volumes. Native GPU access was
verified on the RTX 4060; completed vector collections can be republished from
disk caches after changing engines. The image pins package code for long runs.

Configure the ignored local `.env` with the team's authorized user keys. Do not
paste values into commands or commit the file. Then, from this repository:

```bash
docker --context default compose -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml build ai-scientist
docker --context default compose -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml up -d qdrant

docker --context default compose -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml run --rm -T ai-scientist \
  python scripts/run_course_rag.py \
  --from-run <finished-baseline-run> --paper 1 \
  --run-id <new-rag-run> --models all \
  --api-key-count 2 --concurrency 30 --requests-per-minute-per-user 15
```

`all` means the frozen parent baseline cohort, not a fresh catalogue. The wrapper
uses the split-only strategy so this experiment adds course retrieval without
calculator or checker calls. It reuses baseline references and grading criteria.
Whole-paper baseline versus question-wise RAG also changes request granularity;
score differences alone cannot attribute improvement exclusively to retrieval.

Repeat the exact command with `--resume` after interruption. Changed code, model
selection, source hashes or settings invalidate strict resume. Never edit an old
run config to bypass this check. Use `--prepare-only` to build the course index
without solving, or `--no-visual-embeddings` for an explicitly different text
retrieval configuration. These commands process real data only when the human
has authorized that operation; they are not standing permission for assistants.

## Prepare all courses and papers once

The library job covers eligible material under `data/organized/context/` and all
PDF/DOCX papers under `data/organized/questions/`. It never indexes the solutions
root. It processes four document jobs concurrently, using spawned conversion
workers and one shared GPU encoder to fit the 8 GB GPU. GPU encoding is serialized
through that encoder while conversion and API requests overlap. It does not load
four copies of the model. CPU scheduling weight is raised to 4096 relative to
other containers; GPU availability does not guarantee exclusive GPU use.

```bash
docker --context default compose -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml run --rm -T ai-scientist \
  python -m scripts.prepare_rag_library \
  --run-id <library-run> --api-key-count 2 --workers 4
```

Optionally add `--benchmark-run <new-rag-run> --from-run <baseline-run> --paper 1
--models all` to solve and grade paper 1 concurrently with the library job. Both
share the same request limits, vector store and GPU encoder. Add `--resume` after
interruption of that benchmark. Preparation always reuses valid content caches;
a failed item does not prevent other papers/courses from being prepared.

Course indexes use the same selection and identity as the one-paper runner, so
runtime reuses them. Paper page/chunk text vectors and visual query vectors are
stored separately from course vectors. Paper page-image vectors have their own
collection and never enter course evidence retrieval. A runtime question query
that differs from a precomputed layout chunk is embedded ad hoc once and cached
by query and encoder identity. Preprocessing does not claim to predict every
future LLM-generated question query. Missing Qdrant collections are republished
from private disk caches without recomputing valid embeddings.

## Scheduling and fallbacks

`--api-key-count N` defaults to one and has no fixed count ceiling. It selects
`SWISSAI_RESEARCH_API_KEY`, `SWISSAI_RESEARCH_API_KEY2`, `...KEY3` and so on.
Each must belong to a different authorized user. Missing or duplicate keys are
rejected without printing values. Each has its own 15 starts/minute limiter:
N keys allow at most N times 15 starts/minute. The example uses two, allowing 30.
Concurrency 30 controls requests in flight, not starts per minute. Duplicate keys
are deduplicated. New RAG scripts coordinate per-key start reservations through
ignored quota files. Older runners without that shared quota directory must be
budgeted separately. Retries and remote tokenization use the same scheduler.

Up to three transient attempts respect `Retry-After`. Retrieval failures record
BM25, fused-order or text-retrieval fallbacks. Failed local image encoding is
reported as text retrieval only, never as successful visual retrieval.

For solver limits, the pipeline first omits added course images while retaining
original question images, then tries question-only input, then literal question
text if needed. Text-only models get text and report omitted visuals. No question
text is silently truncated. A RAG run can finish with a question-only fallback;
consult the recorded final state before interpreting its score.

## Outputs and timing

All experiment outputs stay ignored:

- `data/rag/courses/`: explicit manifests, immutable course indexes and assets.
- `data/rag/requests/` and `image_embeddings/`: reusable private response/vector caches.
- `data/rag/query_embeddings/` and `papers/`: reusable query vectors and paper indexes.
- `data/rag/library_runs/<run-id>/status.json` and `progress.log`: item counts,
  failures, elapsed time and content-free progress for the bulk job.

- Index sibling `evidence/`: frozen selected chunks, provenance, actual reranker,
  query scope, limitations and fallback labels.
- `data/rag/timings/<run-id>.json` and `.log`: cycle timing and content-free progress.
- `results/pipelines/<run-id>/`: scores, paired comparisons, report, frozen config,
  per-paper retrieval traces, `timings.json` and `cycle_timing.json`.

New library failures record their exception class, a recognized HTTP/transport
code where available, and a source-code location. They never log document text
or the raw exception message. HTTP 429 retries remain bounded; an exhausted item
is recorded as failed while later items continue. A prepared item is not proof
that every course or paper has finished successfully.

Wall-clock measurements separate course preparation, question preparation, solver
graph and grading. Summed request durations can exceed wall time under concurrency.
`request_statistics` counts requests actually started by that invocation, excluding
cached historical requests. Resume timing retains its previous execution record;
per-paper graph timing describes the original cached graph execution.

Reports and traces are private derived artifacts. They may contain source paths,
question identifiers or responses; do not upload them to coding assistants.

## Independent module interface

```python
module.id
module.descriptor
await module.prepare(question_jobs, shared_execution)  # optional preprocessing
new_paper, trace = module.apply(job, prepared_paper)     # frozen evidence only
```

`run_harness(..., module_resources={module_id: {name: resource}})` passes trusted
in-process resources to the selected module's preparation step. The wrapper uses
this only to share its visual encoder; the frozen index records encoder identity.

Register trusted factories in `ai_scientist_harness.modules`. Ordered plans use
explicit versioned IDs and configurations; `module_plan_id` fingerprints them for
comparison. No arbitrary import paths are loaded from data. This provides stable
identities for later module search; a tree-search controller is not implemented.
Tune configurations on development papers and freeze them before held-out scoring.

`course-rag-v1` remains available as the local BM25-only variant. Its
`scripts/course_rag.py` accepts an explicit ignored `--sources-file` manifest
(`schema_version: 1`, `documents: [{course, source}]`) and a new `--output` JSON
path. Both v1 and v2 can be selected by `scripts/run_harness.py --modules-file`.
Use `--list-modules` to list IDs without reading data or loading credentials.

## Verification

Tests use invented temporary documents and mocked HTTP transports. They exercise
conversion, course isolation, leakage controls, visual routing, payload limits,
shared retrieval, retry/recovery, quotas, output preservation and full-cycle
resume. See [architecture review](COURSE_RAG_ARCHITECTURE_REVIEW.md) for remaining
quality and performance limitations.

```bash
uv sync --locked --extra test --extra toolkit --extra harness
.venv/bin/python -m unittest discover -s tests -v

docker --context default compose -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml run --rm -T ai-scientist \
  python -m unittest discover -s tests -v
```

Live synthetic provider probes and a separately authorized real-paper run are
reported separately from the mocked suite. Passing wiring tests does not establish
answer quality, absence of contamination or a positive score improvement.

GPU calibration on 2026-11-04 (RTX 4060 Laptop, 8 GB): a synthetic 1240x1754
page took 9.813 seconds for the first embedding including model loading. Ten warm
image embeddings took 0.811 seconds total (0.081 seconds/image), with the encoder's
131072-pixel limit. A separate synthetic image/query probe used about 4085 MiB
peak allocated VRAM. These are encoder measurements, excluding file conversion,
OCR, network requests and database publication; actual course timings are recorded
in the ignored run artifacts.
