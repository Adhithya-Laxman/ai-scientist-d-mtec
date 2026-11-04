# Course RAG architecture review

Reviewed 3 November 2026 by an architecture review agent and an independent
execution-path review. Scope: the current `course-rag-v1` working tree, its
LangGraph integration, shared runner, grading and comparison outputs.

**What this change does:** A local course index enriches each question packet
before the existing solver, calculator and checking flow. Ordered module IDs,
configuration fingerprints and retrieval traces support later comparisons.

The separation between solving and grading is sound. **Fix the image fallback,
failure isolation and measurement defects before trusting a large RAG comparison
or using the results to select a winning module combination.** The audit confirms
execution mechanisms; it does not measure changes in real exam accuracy.

Only code, documentation and invented temporary fixtures were used. No real
course materials, papers, solutions, manifests, results, logs or credentials were
opened. Synthetic model requests used mocked HTTP. This pass changes documentation
only; the findings below remain unfixed.

## Architecture and critical path

```mermaid
flowchart TD
    C[Explicit course source list] --> I[Sequential conversion, rendering and optional OCR]
    I --> X[(Immutable local course index)]
    X --> V[Load index and validate all source and artifact hashes]
    V --> P[Select one paper and obtain its question page map]
    P --> R[Parallel model x question branches: course retrieval]
    R --> S[Shared runner: preflight, queue, solve]
    S -->|calculator requested, at most 3 rounds| T[Local calculator]
    T --> S
    S --> K[Check or format; schema retries if needed]
    K --> J[Wait for every question and model branch]
    J --> G[Grade model submissions sequentially]
    G --> O[Render answer PDFs, compile grades and write reports]
    O --> N[Next paper]
```

The HTTP concurrency/rate limits apply through one shared `Execution` per process.
They do not limit all local graph preparation work or coordinate independent
processes. Papers are solved and graded one at a time. The slowest solving branch
therefore delays grading and the next paper.

Source: `graph.py:140-157`, `run.py:209-244`, `runner.py:47-85`, all under
`src/ai_scientist_harness/` except the runner under `src/ai_scientist/`.

## Must fix before relying on comparisons

### 1. RAG image rejection can remove the original question images

**Evidence: confirmed synthetic full-cycle reproduction.**

A question-only request contains one image, which the provider accepts. RAG adds
a lecture image. When the provider rejects two images, the shared runner retries
the entire request as Markdown. It does not first remove the optional course
image while preserving the original question image. For a figure-dependent
question, enabling RAG can remove information that the non-RAG request retained.

The module trace also remains stale after this runner-level adaptation. The
synthetic mock accepted at most one image and returned HTTP 400 with
`At most 1 image is supported; too many images` otherwise. Two question branches
produced:

```json
{
  "request_image_counts": [2, 0, 2, 0],
  "final_input_mode": "markdown",
  "reported_module_final_attached_images_per_question": [1, 1],
  "reported_module_visual_information_omitted_per_question": [false, false]
}
```

The raw runner adaptations contain `images_rejected_text_fallback`, but the RAG
trace still says `final_input=retrieved_context` and claims an attached image.

**Smallest fix:** handle RAG-specific image rejection before generic image removal:
retain question images with course text, then try question-only images, then the
existing text fallback. Derive final module image counts and omission flags from
the actual accepted request, not the initially prepared packet.

**If skipped:** the harness can reduce answer quality and misattribute that change
to the model or retrieval instead of lost question evidence.

Sources: [course_rag.py:229](../src/ai_scientist_harness/course_rag.py#L229),
[runner.py:299](../src/ai_scientist/runner.py#L299),
[runner.py:399](../src/ai_scientist/runner.py#L399),
[stage.py:88](../src/ai_scientist_harness/stage.py#L88).

### 2. One module exception can prevent every model on a paper from being graded

**Evidence: confirmed synthetic graph reproduction and traced outer handler.**

The graph does not turn a module exception into an individual failed question.
If one branch raises, `run_jobs` raises before `_merge` publishes results. The
outer paper handler then creates failed/ungraded rows for every selected model.
A synthetic Q1 completed while a synthetic Q2 module raised `PipelineError`;
the graph raised and returned no results. Completed raw model-call artifacts
can survive, but the paper report loses those successful branches.

**Smallest fix:** validate global configuration and integrity failures before
execution, then isolate recoverable runtime failures at the question boundary.
Return explicit failed-unit records and preserve successful units. Never turn a
privacy or integrity failure into an apparently valid question-only success.

**If skipped:** one unavailable image or teammate module failure can erase a
paper's comparison coverage, waste completed inference and bias the winner set.

Sources: [graph.py:68](../src/ai_scientist_harness/graph.py#L68),
[graph.py:142](../src/ai_scientist_harness/graph.py#L142),
[stage.py:172](../src/ai_scientist_harness/stage.py#L172),
[run.py:214](../src/ai_scientist_harness/run.py#L214).
LangGraph documents [parallel-node exception handling and checkpoint recovery](https://docs.langchain.com/oss/python/langgraph/use-graph-api).
The current graphs compile without a checkpointer; existing per-call persistence
is not equivalent to durable graph state or saved retrieval traces.

### 3. Successful fallback can lose known token totals and inflate call counts

**Evidence: confirmed synthetic full-cycle reproduction.**

An enriched packet failed local preflight, then question-only solving succeeded
with reported token usage. The failed preflight record had zero request attempts
and null usage. Aggregation requires numeric usage in every record, so that null
erased the known successful usage. `model_calls` also counted the blocked record.

```json
{
  "solver_status": "success",
  "score_row_prompt_tokens": "",
  "score_row_completion_tokens": "",
  "reported_model_calls_per_question": [2, 2],
  "actual_successful_generation_requests_per_question": [1, 1]
}
```

**Smallest fix:** count preflight checks, generation requests and retries
separately. Zero-attempt records do not contribute to network usage. If an actual
request lacks usage, retain known totals with an explicit incomplete-usage flag.

**If skipped:** tree search cannot reliably compare efficiency, and successful
fallbacks can appear to have unknown cost or more model calls than they made.

Sources: [stage.py:113](../src/ai_scientist_harness/stage.py#L113),
[stage.py:204](../src/ai_scientist_harness/stage.py#L204),
[stage.py:235](../src/ai_scientist_harness/stage.py#L235).

### 4. Summed call elapsed time is not user-visible latency

**Evidence: confirmed by execution-path tracing.**

Harness `elapsed_seconds` sums per-call elapsed times, including overlapping
queue waits across parallel questions. It excludes local retrieval and preflight
time that occurs before the runner's call timer. The comparison then places this
number beside a whole-paper baseline call's elapsed time. Neither represents a
complete, consistently measured baseline-versus-harness wall-clock comparison.

**Smallest fix:** record paper/model start and completion times, phase wall times,
request queue time and provider latency separately. Retain summed call work under
an accurately named field. Include grading/export time only in an end-to-end metric.

**If skipped:** a faster configuration can look slower, and efficiency-based
module selection can rank candidates incorrectly.

Sources: [runner.py:283](../src/ai_scientist/runner.py#L283),
[runner.py:341](../src/ai_scientist/runner.py#L341),
[stage.py:204](../src/ai_scientist_harness/stage.py#L204),
[run.py:105](../src/ai_scientist_harness/run.py#L105).

## Where the architecture can weaken an LLM answer

These mechanisms are observable in code or synthetic retrieval. Their effect on
actual model accuracy still requires controlled model experiments.

| Mechanism | Concrete trigger and effect | Smallest mitigation | Evidence |
|---|---|---|---|
| Output allowance shrinks before fallback | Extra text/images fit inside the input window but leave little room for worked answers. Output becomes `context_tokens - input_tokens`; a packet can pass preflight yet truncate its answer. | Reserve a model-appropriate answer allowance, reducing optional whole chunks/images before consuming that reserve. Keep the original question intact. | `budgets.py:75-89`; `course_rag.py:217-242`. |
| Retrieval targets other questions on a shared page | `job.qid` does not select query text. A packet containing depreciation Q1 and a longer inventory Q2 retrieved inventory material for the Q1 job in the synthetic probe; Q1 alone retrieved asset material. | Version a target-question query based only on question sources, retaining shared instructions and dependencies. | Synthetic retrieval; `stage.py:50-66`, `course_rag.py:198-211`. |
| Fixed chunks split definitions and formulas | A 240-word chunk ended at the term “depreciation”; its formula continued in the next chunk. Querying that term retrieved only the first chunk, omitting the formula continuation. Whitespace flattening can also weaken table/formula relationships. | Add bounded adjacent chunks or structure-aware splitting, preserving page/slide locators and table blocks. | Synthetic retrieval; `course_rag.py:133-140`. |
| Positive lexical overlap is treated as enough evidence | BM25 accepts any positive score. Synonyms, one-letter variables and image-only pages can miss; irrelevant passages with matching terms can still be injected. | Measure retrieval precision/recall on development fixtures, add an explicit no-useful-evidence state and evaluate a separately versioned hybrid retrieval variant if needed. | Disclosed lexical limitation; `course_rag.py:154-156,205-228`. |
| Checking can revise a correct answer incorrectly | The same model reviews its own draft without a reference answer. More calls do not establish that the revision is better. | Use existing calculator/check/split-only ablations and repeated runs; keep grading feedback outside held-out solving. | Architectural hypothesis; `graph.py:109-118`, `prompts.py:71-82`. |
| Earlier modules can steer later retrieval | Modules transform the packet in sequence; a later retriever queries the already-enriched Markdown. Earlier excerpts can influence what later modules retrieve. | Keep an immutable target-question query separate from accumulated reference material; record ordered plans as distinct conditions. | `stage.py:79-85`, `course_rag.py:202`. |
| Context fallback removes all optional modules at once | `context_limit` immediately selects the original question packet; it does not first reduce the lowest-ranked RAG chunks or only the oversized module. | Use a recorded, bounded reduction policy for optional context. Treat question-only fallback as a distinct delivered condition. | Disclosed fallback policy; `stage.py:88-104`. |

The source allowlist and exact-hash exclusion are useful controls, but do not
detect extracted/reformatted evaluation answers or near-duplicate worked examples
inside lecture material. Reference-content checks and development/evaluation
splits remain necessary. Retrieved text is untrusted data; the prompt label is
not proof of resistance to prompt injection.

## Which steps take longest

The order below is a capacity-planning expectation, not an ETA from real runs.
Actual bottlenecks depend on model latency, source layout, filesystem speed and
the inherited execution configuration.

| Stage | Why it can be long | Scaling and evidence |
|---|---|---|
| Solver generation and request queues | Every model answers every question. Calculator continuations and final checking add sequential requests within each question. Slow model branches hold the paper barrier. | `graph.py:79-118,140-157`; HTTP limits in `runner.py:47-85`. Usually the main repeated cost. |
| Remote tokenization and retries | A distinct payload can require a `/tokenize` call before generation. Even an unavailable tokenizer can cost a request before provider-enforced fallback. Both share the request-start limiter. Transient attempts and `Retry-After` add delay. | `runner.py:109-149,190-202,294-295,373-441`. Cached identical preflights can avoid network work on resume. |
| Semantic grading | Models are graded sequentially. Each pending semantic submission can need a judge call and schema retries. A long judge response prevents the next submission and next paper from advancing. | `pipeline.py:320-361`, `run.py:209-223`. Local objective checks avoid judge calls when nothing remains pending. |
| Initial conversion, rendering and OCR | Sources and pages are processed sequentially. One visual/uncertain page triggers rendering of the whole document at 200 DPI. Slide conversion and OCR each have 120-second subprocess timeouts. | `course_rag.py:49-75,117-150`; `documents.py:63-78`. This can dominate initial indexing for scans or difficult slides. |
| Corpus validation on every launch/resume | The constructor hashes every source and derived artifact in the index, including courses not ultimately selected. Large image collections and Docker/Windows bind mounts amplify I/O. | `course_rag.py:171-183`. Prefer appropriately scoped immutable collections; do not remove integrity checks. |
| Repeated local retrieval and image loading | Every model/question rebuilds course term counts, frequencies and rankings; identical queries are not cached. Selected PNGs are read/hashed again. | `course_rag.py:198-211,233-242`; invoked once per job by `stage.py:164-173`. Cache immutable retrieval statistics and bounded image data before large sweeps. |
| PDF compilation and durable artifact writes | A separate Chromium process renders each graded submission; toolkit compilation follows. Request/response snapshots include image payloads, with crash-safe writes and filesystem synchronization. | `pipeline.py:416-434`, `submission_pdf.py:85-96`, `results.py:90-128`. Can become visible on fast/cached inference or slow shared disks. |

The graph creates all model/question jobs before inference. HTTP concurrency
does not bound every prepared packet or base64 payload already waiting for a slot.
Repeated copies of the same retrieved page across many jobs can raise memory and
I/O pressure. Synchronous LangGraph preparation nodes use executor threads in the
installed implementation; they should not be described as directly blocking the
async event loop. CPU contention and synchronous serialization elsewhere still
matter. LangGraph supports an explicit [graph task concurrency limit](https://docs.langchain.com/oss/python/langgraph/use-graph-api).

### Request-count lower bounds

For one paper, let `M` be the number of models, `Q` the number of question units,
`k` the calculator rounds per unit and `s` the final structured-output attempts.

```text
normal harness generation calls = M × Q × (1 + k + s)
split-only generation calls     = M × Q × s
request-start floor in minutes  = (cold HTTP request count - 1) / starts_per_minute
```

With the current graph, `k` is at most three; `s` is bounded by the inherited
schema-attempt setting. Without retries, no calculator rounds and one successful
check, the normal harness uses two generation requests per unit. Remote
tokenization can add one cold preflight request per payload. Transport retries,
context alternatives, question mapping and grading add more requests.

**Illustration only:** 28 models × 20 question units means 1,120 generation
requests for the two-call flow. At 10 starts/minute, their start-spacing floor is
111.9 minutes. With one remote preflight for each, 2,240 total requests give a
223.9-minute floor. These figures exclude final response completion, grading,
conversion, retry delays and source preparation; they are not predictions for a
particular paper or the current available model count.

Concurrency can impose a tighter bound. For a roughly uniform class of requests
with mean service latency `L` seconds and concurrency `C`, an approximate capacity
ceiling is `min(R, 60 × C / L)` starts/minute, where `R` is the configured rate.
Mixed preflight/generation traffic needs separate service-time measurements.
Increasing graph parallelism alone cannot overcome the provider rate or model
generation time. Separate processes each have their own limiter: later tree-search
branches should share a scheduler rather than multiplying independent limits.

The configured request timeout is a read timeout, not a full workflow deadline.
Repeated attempts, preflights, queues and uncapped positive `Retry-After` delays
can make a job take much longer than one timeout setting. HTTPX defines the read
timeout as waiting for a response-data chunk; see its [versioned timeout documentation](https://github.com/encode/httpx/blob/0.28.1/docs/advanced/timeouts.md).

### Synthetic local retrieval measurements

Python 3.12.13, existing locked harness environment, one invented Markdown source
per corpus, 240 words/chunk, no images/OCR/network. The same query was applied
three times and the table reports median application time. Index load includes
the normal source/index validation. Times describe this local run only.

| Indexed chunks | Index build seconds | Load seconds | Median retrieval seconds |
|---:|---:|---:|---:|
| 200 | 0.0393 | 0.0102 | 0.0138 |
| 1,000 | 0.0623 | 0.0219 | 0.0468 |
| 3,000 | 0.1582 | 0.0414 | 0.1541 |

At that last measured per-application time, 28 × 20 repeated applications represent
about 86 seconds of serial-equivalent retrieval work. This is not a wall-clock
prediction under threaded execution. Real slide rendering, OCR, image reads and
provider work are absent from this benchmark. The repeated near-linear scan is
confirmed; production dominance over inference is not.

## Module composition and tree search

The registry currently supports ordered **context transforms**, each exposing
`apply(job, prepared_paper)`. All run before solving. Calculator/checking remain
fixed graph variants. This is sufficient for context ablations, but not for
arbitrary dynamic tool nodes, branching web loops or retrieval after a draft.
The limitation is already described in the setup guide; do not label this as a
completed general graph-plugin or tree-search engine.

Two identity issues matter before a search orchestrator is added:

1. `module_plan_id` fingerprints module descriptors only. It excludes the base
   variant, model, prompt and execution budgets. Use the full frozen experiment
   configuration to identify a candidate, not just this plan ID.
2. `_code()` hashes only the two project packages. A registered factory implemented
   outside them can change while keeping its descriptor identical. Require an
   implementation digest for external modules or include their implementation
   files in the frozen snapshot before allowing cached results to be reused.

Sources: [modules.py:14](../src/ai_scientist_harness/modules.py#L14),
[stage.py:79](../src/ai_scientist_harness/stage.py#L79),
[run.py:39](../src/ai_scientist_harness/run.py#L39),
[run.py:174](../src/ai_scientist_harness/run.py#L174).

To explain **why** a configuration helped, compare it against the same
question-wise control with the same model, paper, frozen guide and judge. A
whole-paper baseline versus question-wise RAG changes multiple factors. Report
actual delivered context, completion/graded coverage, answer score, uncertainty
and correctly separated runtime/token metrics. Retrieval traces show what was
supplied; they do not establish a causal explanation of the score change.

One missing valid question currently leaves the model/paper ungraded. This is an
existing explicit policy, not a new RAG defect. Comparing only jointly graded
pairs can nevertheless select easier/successful cases. Retain the coverage gaps
and full intended evaluation population when presenting improvements. LLM judging
adds noise; small score changes need repeated or independently checked evidence.

## Recommended sequence

1. Preserve original question images during optional-context rejection and derive
   traces from the accepted payload.
2. Correct token/request accounting and add proper phase/wall-clock measurements.
3. Isolate recoverable question failures while preserving successful units and
   retaining strict global privacy/integrity failures.
4. Protect answer capacity, target retrieval queries and retain adjacent structure.
5. Cache course statistics and repeated retrieval; bound graph preparation/memory.
6. Freeze complete candidate identities, then run controlled development-set
   ablations before building a larger tree-search sweep.

**Verdict: fix findings 1–4 before using the report to choose the best harness.**
The current source separation and shared runner are worth keeping. No new
multi-agent supervisor, vector-database service or broad plugin framework is
needed to address the confirmed defects.

**Not checked:** real-material retrieval relevance, real LLM accuracy, current
endpoint latency/image caps, Docker/Windows runtime throughput or production ETA.

### Evidence record

The architecture reviewer reproduced the image-rejection path, branch failure
and null-usage path using `tests/test_harness_pipeline.py` fixtures, invented
documents and `httpx.MockTransport`. The independent probe used `CourseRAG`'s
public interface in an ignored temporary Git repository to measure scaling and
assert the shared-page-query and chunk-boundary cases. Zero live model requests.

For source-version identification, the audited code snapshot fingerprint is:

```text
0eede7e969aac4354d2a744ecdc3ca1160bb06ab37eb7399d52f5eb19d3e618b
```

It is `ai_scientist.storage.fingerprint` of the relative-path-to-`file_hash` map
for these files: `course_rag.py`, `modules.py`, `graph.py`, `stage.py`, `run.py`,
`prompts.py` under `src/ai_scientist_harness/`, plus `runner.py`, `budgets.py`,
`pipeline.py` and `models/common.py` under `src/ai_scientist/`. Line references
describe that snapshot and may move after fixes.

## Implementation follow-up: 4 November 2026

The review above describes its original v1 snapshot, not the current source.
The v2 implementation addresses these mechanisms with synthetic behavioral tests:

- Course-image rejection drops retrieved images before original question images.
  The final trace records the accepted input and omitted visual evidence.
- Blocked preflights no longer erase known token totals. Trace counters distinguish
  model calls, request attempts and preflights that never sent a solver request.
- Separate wall-clock records measure course preparation, retrieval preparation,
  solver graph and grading. Historical component durations remain available.
- Target-question retrieval queries are prepared once without references or
  grading rules. They are explicitly labelled unverified LLM extraction; failures
  retain the question-packet query with its broader scope recorded.
- Structured overlapping chunks retain line breaks; this reduces boundary loss
  but does not guarantee faithful extraction of tables or formulas.
- Hybrid retrieval and reranking are prepared once per question, shared by models
  and reused across runs. Solver branches do not repeat embedding calls.
- Local image vectors and remote text vectors use separate collections and query
  encoders. RRF combines rankings; no incompatible vector spaces are mixed.
- The graph has a configured concurrency bound. Two independently authorized user
  keys have separate start limits and durable quota files for new RAG processes.
- An interrupted vector publication reuses saved embeddings and verifies an
  existing collection's vector configuration before publishing remaining points.

Known limitations remain: an unexpected exception escaping a question branch can
abort its paper; ordinary provider failures returned as records are preserved.
The current grading policy leaves a model-paper ungraded when a question has no
usable answer. The basic registry supports ordered context modules, not a complete
arbitrary graph/tree-search controller. Filename and exact-hash exclusions cannot
prove absence of evaluation answers in worked course examples. Query extraction,
OCR, automatic marking and chat-based reranking can each introduce errors.

The longest cold path is local document conversion/OCR and visual encoding over
all selected course pages. This work is cached. Warm execution is usually dominated
by model requests, per-user start limits, tokenization and long-tail timeouts.
Grading remains downstream of the solver graph. A maximum of three transport
attempts can make one timeout-bound request take several timeout intervals.
Performance must be measured on the actual selected course; no fixed ETA follows
from the synthetic tests. See `COURSE_RAG.md` for current commands and artifacts.

The independent v2 follow-up additionally found and prompted regressions for
sharing the visual encoder, rejecting query/index encoder mismatches, preserving
question identity through earlier modules, resuming after preparation before any
harness directory exists, retrying malformed successful embedding responses, and
rejecting a changed source selection after interrupted index publication. Text
vectors are released after publication before loading the visual encoder.

Qdrant volume loss is covered by preparation recovery: course collections and
paper/query collections are republished from cached vectors, retaining the frozen
course index identity. Runtime queries absent from the query store are filled ad
hoc. Already-frozen degraded retrieval evidence is still reused; a new retrieval
configuration/index version is required to recompute it. Merely choosing a new
run ID intentionally reuses the same evidence. Malformed reranker replies
also retain their recorded fallback; embedding replies are validated before
reusable publication and older invalid embedding responses are archived locally.
Large visual corpora still accumulate their image vectors during publication;
streaming those batches is a future memory improvement if measured course sizes
require it. No real course size or quality was inspected for this review.

Bulk preparation uses bounded spawned conversion workers and one GPU encoder.
Local encoding rejects missing CUDA. Course preparation and the paper benchmark
share the encoder, vector clients and per-key request limiters. Query layout
chunks are cached ahead of time; generated question-specific queries may still
need their first embedding at runtime. Visual encoding is serialized to avoid
multiple copies of the 2B model exhausting the 8 GB GPU.
