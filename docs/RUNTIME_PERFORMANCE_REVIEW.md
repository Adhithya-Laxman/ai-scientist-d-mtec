# Runtime performance and combined harness review

Reviewed 2026-11-04 using source, synthetic fixtures and mocked transports only.
No private data, operational results, credentials or live model inference were
accessed. This review does not change the active preprocessing container.

The existing design already runs independent question/model jobs concurrently.
The largest practical improvements are fewer remote calls, spreading work across
models, overlapping remote waits, and preventing repeated failed requests.
Process priority does not increase a remote provider quota.

## Verified condition mapping

`matrix.py:18,180–204` selects these conditions in the requested order. Each case
has a distinct child run and independent solver conversations. Every case uses
the same frozen parent model cohort and grading artifacts. RAG attaches evidence
before solving; calculator and web are optional tools selected by the solver.

| Order | Condition | Calculator available | Web available | Course RAG attached | Solver path |
|---|---|---|---|---|---|
| 1 | calc+web+rag | Yes | Yes | Yes | solve → tools as requested → format |
| 2 | calc | Yes | No | No | solve → calculator as requested → format |
| 3 | web | No | Yes | No | solve → web as requested → format |
| 4 | rag | No | No | Yes | direct structured answer |
| 5 | calc+web | Yes | Yes | No | solve → tools as requested → format |
| 6 | calc+rag | Yes | No | Yes | solve → calculator as requested → format |
| 7 | web+rag | No | Yes | Yes | solve → web as requested → format |
| 8 | none | No | No | No | direct structured answer |

All matrix variants disable model review and revision. Tool availability does not
mean a model actually requests or successfully uses the tool. The report must
retain actual tool calls, input fallbacks and coverage.

## Correctness findings to resolve first

### P1: A draft requesting calculator and web can lose its calculator request

Evidence: `graph.py:165–185`. `after_solve` routes to web first when both fenced
blocks occur. The web node returns to a new solver call without executing the
calculator block from that draft. If the model does not repeat it, the requested
calculation is never run.

A synthetic graph invocation with both `search` and `calc` blocks returned a
final answer with `search_rounds=1`, `calc_rounds=0`, and no calculator feedback.
The existing eight-condition integration test emits only a search block, so it
does not exercise this interaction.

Small fix: run both enabled requests from the same draft before the next solver
call, enforcing each tool's existing round limit independently. Running local
arithmetic alongside the awaited search avoids an extra solver round. Parent
implementation was pending when this review was written.

### P2: Temporary web errors become persistent cached search results

Evidence: `web_search.py:212–224`. An operational failure becomes a nonempty
`Search error` list, which is then cached. Later calls use that failure without
trying the now healthy search service.

A synthetic 503-then-200 experiment made two initial network attempts, zero
recovery attempts, and returned `Search error` again. Keep operational failure
traces, but cache only successful search results. Parent fix pending.

### P2: Parallel grading needs identical-call coordination

Evidence: `pipeline.py:93–104,316–399`; `results.py:32–41`. The deterministic
judge run ID depends on the input, model and prompt, rather than submission ID.
This appropriately reuses an identical judge request during serial grading.
Naively gathering graders lets identical answers contend for the same RunStore
directory/lock; one can fail instead of reusing the result.

Use an in-flight lock or shared task keyed by the existing deterministic call ID
before starting concurrent grading. Preserve anonymous candidate inputs; do not
add model identity to the judge prompt to avoid the collision. Keep per-model
grade files and assemble combined CSV/compilation once, in deterministic order.
Parent concurrent grading and call coordination pending.

### P2: Shared cooldown must cover requests already waiting

Evidence: `runner.py:48–74,113–121`. The durable limiter currently reserves a
future start before sleeping. A new `Retry-After` pause must invalidate or
recheck those reservations. Sleeping all queued calls until the same deadline
would release a burst.

Preserve per-key pacing and share cooldown state across processes. Recheck after
waking; reserve another spaced slot when a reservation precedes a newer
cooldown. Never await while holding `flock`, never shorten an existing cooldown,
and avoid holding one key's lock while waiting on another key. Existing numeric
quota files need compatible handling. Test cancellation, two Execution objects,
two processes, queued requests, HTTP-date `Retry-After`, and an unaffected second
key. Fake clocks must advance realistically for these tests.

The HTTP semaphore is currently acquired before waiting for a key's limiter.
Cooled-key waiters can therefore consume request slots and delay a healthy key.
Moving pacing outside that semaphore without rechecking actual start time can
also create a burst after connection slots become available. Treat scheduling
and actual network starts as one contract. Parent cooldown change pending.

## Performance priorities

| Priority | Change | Evidence and expected effect | Risk / verification |
|---|---|---|---|
| 1 | Batch missing runtime question vectors | `hybrid_rag.py:367–481`, `query_vectors.py:39`; previously one text-embedding request per question. Parent working change prefetches missing query vectors together before parallel retrieval/reranking. Twenty missing queries can become one text request. | Confirm identical vectors/order and warm-cache zero calls. Do not enlarge retrieval chunk length or evidence budgets. |
| 2 | Overlap independent model preflights | `runner.py:325–351` previously awaited each tokenization serially, before any generations. Parent working change gathers bounded preflights. | Deduplicate equal paper/model pairs before gathering; identical pairs otherwise write the same cache and waste quota. Check actual successful generation, not only concurrent blocked preflights. |
| 3 | Interleave questions across models | `stage.py:252–264` creates model-major jobs; `graph.py:358–359` runs only `max_concurrency` units at once. At concurrency 8 the first eight units may all hit one model. | Question-major/model-minor ordering is a small, prompt-preserving change. Distinct model names may still share backend hardware. No claimed speedup until measured. |
| 4 | Concurrent independent grades, with identical-call coordination | `pipeline.py:320–399` grades models serially. Each model may wait for normalization and judging before another starts. | Use bounded concurrency through the same Execution. Local objective grading already needs no API call. Final CSV/toolkit compilation remains one writer. |
| 5 | Cache lexical corpus statistics once | `course_rag.py:223–228` tokenizes every course chunk and reconstructs document frequencies for every new retrieval query. | Cache per-course token counts/lengths/frequencies in the loaded module; preserve exact scoring and tie order. CPU time needs measurement before prioritizing over remote calls. |
| 6 | Reuse public search connections and coalesce identical queries | `web_search.py:200–201,235–236` opens a client per uncached query and handles up to three queries serially. | Bounded query concurrency can reduce search latency independently of Swiss quota. Coalescing must share public evidence only, never raw solver answers. Preserve privacy guards and query order. |
| 7 | Overlap cold text and image preparation | `hybrid_rag.py:248–266` completes remote course text embedding before local image embedding. | Relevant to cold preparation, not warm runtime. One shared CUDA encoder stays serialized on the 8 GB GPU; avoid two models or unmeasured image batches. Do not change the active run. |

The bulk text embedding function already uses calibrated batches up to 1,024
inputs, reuses legacy eight-input caches, and splits rejected oversized batches.
This is a request batch size, not a reason to increase the approximately
240-word retrieval chunks or the number of retrieved passages sent to a model.
The largest verified practical request is not a documented hard maximum.

Runtime retrieval already prepares evidence once per question, not once per
model; retrieves/reranks questions concurrently; and reuses frozen evidence
across conditions. `query_vectors.py:71–74` already overlaps text and local
visual-query preparation. Solver HTTP calls share one Execution and a connection
pool. Replacing these with another parallel runner would add complexity and risk
independent quota accounting.

### Request budget places a hard lower bound on duration

For 28 models and 20 question units, the following are conditional lower bounds
with two independent keys at 15 starts/minute each. These assume one remote
tokenization and one successful chat request per model call, no retries, and a
sustained combined 30 starts/minute.

| Work | Remote starts | Pacing floor |
|---|---:|---:|
| One direct call per model/question | 28 × 20 × 2 = 1,120 | About 37.3 minutes |
| Solve plus final format per model/question | 28 × 20 × 2 × 2 = 2,240 | About 74.7 minutes |
| One additional tool-followup call per model/question | Additional 1,120 | Additional 37.3 minutes |
| One judge call per model, if all need it | 28 × 2 = 56 | About 1.9 minutes |

Cold query extraction, reranking, normalization, retries and additional tool
rounds add requests. Exact tokenizer caches or locally verified tokenizers can
reduce these counts, but removing exact preflight without an explicitly recorded
budget policy would change a correctness guarantee. Do not silently do that.
Provider request latency can dominate even when starts are fully utilized.

At 30 starts/minute the required number of in-flight requests is approximately
`0.5 × average request latency in seconds`. Eight in-flight requests saturate
that rate only around 16 seconds average latency or less; a 60-second average
needs roughly 30. The matrix CLI already defaults to concurrency 30. The stopped
benchmark and active preprocessing used different settings; this review makes
no claim about a newly measured live speedup.

Fifteen starts/minute/key is a configured upper ceiling, not proof that a hosted
service will never return 429. Handle rejection with shared cooldown and report
effective accepted throughput; do not add keys or bypass server pacing.

## Fairness, privacy and resume observations

- `none` and RAG-only use a direct structured call, whereas calculator/web cases
  use solve plus formatting even without an actual tool request. These are
  meaningful complete harness conditions, but do not have equal LLM call budgets.
  Report calls, tokens and wall time beside scores.
- Parent grading artifacts/cohorts/toolkit hashes are frozen. New case IDs and
  separate `_Calls` objects keep solver drafts independent. Shared course vectors,
  retrieved evidence and public search caches do not share raw solver answers.
- `matrix_report.py:33–44` defaults to the intersection of graded paper/model
  pairs across conditions and reports coverage. External Artificial Analysis
  references remain separate; no score uploads occur in this code path.
- The HTML metric named summed solver time is a sum of per-call times, not total
  wall time. Real phase/case wall times are recorded separately. Do not describe
  that sum as time the user waited, particularly after increasing concurrency.
- `solve_paper` aggregates only after the whole graph returns. Individual model
  calls are durable, but complete model papers are not published early. This
  explains why call progress and finished graded model counts differ. Streaming
  per-model grading is a larger change and should follow the small improvements.
- Strict resume checks source/code/settings and completed artifact hashes. A
  partial matrix case resumed under identical settings can reuse terminal failed
  calls and its existing harness checkpoint; `--resume` is not fresh retry of
  every failed model. Preserve that distinction in user commands and reporting.
- Bulk question preprocessing embeds approximately 240-word page chunks; runtime
  retrieval extracts complete literal question queries. Their content-addressed
  keys often differ. Full course indexing does not guarantee zero new query
  embedding calls for the first runtime use of each question. Subsequent exact
  query/evidence reuse remains available.
- Web requests use their own client without Swiss credentials. The local
  verbatim-overlap guard blocks some quoted private material; it does not prove
  absence of paraphrase disclosure. Keep this experimental limitation explicit.
- The official single-point Qdrant GET endpoint returns all point details; the
  multi-point/search `with_vector` defaults are a different API. The earlier
  missing-vector hypothesis was not established as a live failure cause.


## Synthetic verification performed

1. `test_harness_matrix.py`: three tests passed, including priority/selection,
   missing-key secrecy, and local browser rendering of separate reference data.
2. `test_harness_pipeline.HarnessPipelineTests.test_matrix_solves_and_grades_eight_independent_conditions_and_resumes_without_calls`:
   passed in 18.949 seconds using the worktree's source and synthetic temporary
   data. It exercised all eight solve/grade leaves, separate IDs, frozen rubric
   reuse, zero network requests on completed resume, source-change rejection,
   and a solver-side reference-secret check.
3. Standalone synthetic graph reproduction: confirmed the simultaneous
   calculator/search request loss described above.
4. Standalone mocked web recovery reproduction: confirmed that a failed cached
   search prevented a later healthy request.

The all-eight test uses one selected solver model and local/mock tokenizer,
embedding, ranking and web transports. It does not prove real compatibility for
all 28 deployments or exercise a draft that requests both tools together.
Parent changes were being written concurrently and require their own final
focused and regression checks before this review's pending items can be called
resolved. The reviewer made no source changes or commits.

## Changes applied after the review

The implementation now executes calculator and web requests from the same draft
before the next solver call, and excludes temporary search errors from useful
search caches. Focused regression tests reproduced both failures before the fixes.
Runtime query vectors are prefetched in calibrated batches, independent preflight
checks overlap with duplicate-input suppression, question jobs interleave models,
and model grades overlap under the shared concurrency limit. Identical judge
requests retain anonymous inputs and share a per-run-ID lock; final score and
criterion rows retain deterministic order before compilation and CSV publication.

Cooldowns use a separate, shared per-key deadline while keeping existing numeric
quota files compatible. A queued start reserved before a later cooldown obtains
a new spaced slot. New calls prefer an available key. The reviewer reran eight
focused tests against the combined changes and found no new launch blocker. The
HTTP semaphore still includes pacing waits; this remains a measured-throughput
follow-up, rather than justification to raise a key's quota.

The final preprocessing-only run completed 18 courses and 74 papers with zero
failures in 1,041 seconds. It reused earlier conversion/embedding caches, so this
is a warm recovery completion time, not a cold end-to-end indexing benchmark.
The next authorized live matrix selects four conditions in order: all three
modules, calculator only, web only, RAG only. Two independent team keys are
configured at 15 starts/minute each and 30 concurrent requests. Actual provider
acceptance, full solve/grade latency and score changes remain live-run outcomes.

Unsupported tokenizer endpoints are now probed once per model and execution.
Only explicit endpoint-unavailable replies permit reuse; rate limits, oversized
payloads and transient server errors do not. Each different payload keeps its
own fingerprinted preflight marker pointing to the original hashed evidence.
Strict preflight still requires exact token counts, and supported tokenizers
count every changed payload. Synthetic tests cover durable resume and these
negative cases. This reduces redundant failed HTTP calls without claiming an
exact input count or bypassing provider validation.

Validation: the full host suite passed 245 tests with three skips before the
last tokenizer-capability slice. Its 12 runner regression tests then passed on
the host and in the final native container. Combined-tool and temporary-search
cache regressions, shared cooldown scheduling and batched retrieval tests passed.
The final container also exercises all eight synthetic solve/grade conditions
and completed resume independently of the four-condition live experiment.

## Budget repair from measured execution

A timing-only snapshot after 16.35 minutes recorded at least 487 HTTP starts,
29.79/minute under the 30/minute combined quota. Of these, 128 generation
attempts were HTTP400 and 103 were tokenization requests. Therefore useful
successful-generation throughput was lower than scheduler utilization; the
snapshot does not support a claim that half of quota capacity was idle.
Numeric error extraction subsequently classified 151 rejected requests: 121
exceeded context when input and requested output were combined, and 30 exceeded
a deployed maximum. None of the 121 reporting exact input counts had input alone
larger than context. Model-by-model counts vary as the run progresses.

Further numeric-only extraction showed successful usage counts and admission
counts disagree for identical requests. The published Swiss gateway forwarding
code does not establish which upstream layer causes that difference. A proposed
one-token usage probe was therefore rejected before live deployment: usage is
not reliable admission-count evidence here.

The implemented policy preserves maximum output. It caches evidenced deployment
ceilings and admission constraints per exact full request; it retains each
layer's allowed output and takes the tightest applicable constraint. Successful
usage remains metrics only. A new input may need one first calibration rejection,
but known same-input failures and deployment ceilings are not rediscovered.
Frozen plans validate their original response hashes. Explicit fresh-ID recovery
validates unchanged sources/configuration, reuses matching successful calls
read-only, and records old artifact hashes. Actual speed improvement remains a
live-run outcome.
