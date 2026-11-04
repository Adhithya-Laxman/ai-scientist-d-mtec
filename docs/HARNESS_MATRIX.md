# Calculator, web and course-RAG experiments

The integrated runner searches all eight leaves of the three-module decision
tree. This is exhaustive subset evaluation: each condition produces its own
answers and is graded separately. It does not choose a new answer using the
grading key, tune on reported scores, or reuse an answer from another condition.

```mermaid
flowchart LR
  P[Frozen baseline papers and grading] --> C{Calculator enabled?}
  C --> W0{Web enabled?}
  C --> W1{Web enabled?}
  W0 --> R0{Course RAG enabled?}
  W0 --> R1{Course RAG enabled?}
  W1 --> R2{Course RAG enabled?}
  W1 --> R3{Course RAG enabled?}
  R0 --> E[8 independent solve-and-grade leaves]
  R1 --> E
  R2 --> E
  R3 --> E
  E --> O[Local paired comparison, execution tree and reference metrics]
```

The module identities are `calculator-v1`, `web-search-v1` and `course-rag-v2`.
RAG uses the versioned context-module registry. Calculator and web search remain
bounded solver tools. Course preparation, model adapters, shared API client,
per-user quotas, response storage and grading are reused from the existing code.

The fixed protocol varies only calculator, web and retrieved course context.
There is no model review or revision loop in matrix conditions. A condition
without solver tools uses one structured call per question; calculator/web
conditions use a draft, bounded tool rounds, and a format step. Tool-related
extra calls are included in latency and usage. The calculator branch's explicit
checks/revision variants remain available as separate experiments.

`none` is the independent question-wise control. The original whole-paper
baseline is also retained, so improvements against that parent can include a
change in request granularity. Do not attribute those differences only to RAG.

## Commands

Run from the integration checkout with its dependencies, or build its GPU image.
`--repo` may point to the original repository holding ignored data, credentials
and results. No dataset is copied or committed into the integration worktree.

```bash
PYTHONPATH=src /path/to/environment/bin/python scripts/run_harness_matrix.py \
  --repo /path/to/private-repository \
  --run-id <new-experiment> --from-runs <baseline-run> \
  --papers 1 --models all --api-key-count 2 --combinations all
```

The default key count is one. Two independent authorized users allow 30 request
starts per minute total, not per second. All new runs coordinate through the
same ignored per-key quota files. The CLI accepts any positive number of
numbered user keys without a fixed count ceiling; concurrency is a separate
in-flight bound.

For Docker, use the native Engine's GPU profile. Mount the original private
repository into the container when running from a separate worktree; the
container's installed package supplies the integration code:

```bash
export AI_SCIENTIST_GPU_IMAGE=ai-scientist-d-mtec:harness-integration
docker --context default compose -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml build ai-scientist
docker --context default compose -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml up -d qdrant
docker --context default compose -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml run --rm -T \
  -v /path/to/private-repository:/workspace/ai-scientist-d-mtec \
  ai-scientist python -m ai_scientist_harness.matrix_cli \
  --run-id <new-experiment> --from-runs <baseline-run> \
  --papers 1 --models all --api-key-count 2 --combinations all
```

The module entry point is included in the built image even when the mounted
repository predates the convenience script. The Python package is pinned in the
image; use a separate image tag when building integration code alongside an
existing run.

For the optimized four-condition paper-1 benchmark, select the conditions in
priority order and keep concurrency separate from each user's request rate:

```bash
AI_SCIENTIST_GPU_IMAGE=ai-scientist-d-mtec:harness-optimized \
docker --context default compose -p ai-scientist-d-mtec \
  -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml run --rm -T ai-scientist \
  python -m ai_scientist_harness.matrix_cli \
  --run-id <new-four-condition-run> --from-runs <baseline-run> \
  --papers 1 --models all --combinations calc+web+rag calc web rag \
  --api-key-count 2 --requests-per-minute-per-user 15 --concurrency 30
```

The two independent keys share all embedding, reranking, tokenization, solving
and judging work at at most 30 starts/minute total. HTTP 429 imposes a shared
per-key cooldown honoring `Retry-After` (60 seconds when absent); queued starts
re-reserve spaced slots and new calls prefer an available key. Concurrency 30
overlaps remote waits without increasing the start allowance. Per-model
preflights and grading overlap, while final CSV/compilation remains coordinated.
Question jobs are interleaved across models; runtime RAG batches missing query
embeddings using the same calibrated limit as bulk preprocessing. See
[runtime review](RUNTIME_PERFORMANCE_REVIEW.md) for measured and unmeasured limits.

The GPU vector-store volume belongs to the Compose project. To reuse the native
vector store from the original checkout, add `-p ai-scientist-d-mtec` consistently
to the integration Compose commands and use the same original repository bind.
Only start the `qdrant` service; do not recreate unrelated running services.

Select only specific conditions with `--combinations calc+web+rag rag none`.
Explicit selections retain their supplied order. `all` uses:

1. `calc+web+rag`
2. `calc`
3. `web`
4. `rag`
5. `calc+web`
6. `calc+rag`
7. `web+rag`
8. `none`

Provide multiple parent IDs after `--from-runs` to cover separate baseline
cohorts. Every condition processes all selected parent/paper jobs before moving
to the next condition. Omitting `--papers` selects all papers in each parent.
`--models all` preserves each parent's frozen cohort rather than rediscovering
the current endpoint catalogue.

Repeat the same command with `--resume` after interruption. Complete conditions
are reused without network calls. Source documents, frozen preparation, course
selection, toolkit, code, cases, models and settings are checked before reuse.
Do not edit a configuration to bypass these checks. Terminal provider/schema
failures retain their original attempt records; resume is not an unlimited retry
mechanism. Use a new experiment or the appropriate recovery workflow for them.

## Results

All outputs remain private and gitignored:

- `results/matrices/<id>/matrix.csv`: condition, parent, paper/model, exam score,
  parent score, percentage-point change, grading coverage, latency, token usage,
  actual input mode, omitted visuals, fallbacks and effective settings.
- `report.html`: offline comparison with model/course filters, metric selection,
  same-pair comparison enabled by default, and separate Artificial Analysis
  reference snapshots inherited from the parent runs. No experiment data is sent
  to Artificial Analysis and no pro API is used.
- `tree.json`: binary module decisions and independent leaf run/status metadata.
- `live.html`, `snapshot.json`: automatically refreshed, sanitized live execution
  dashboard beside the report. The report links to the dashboard. Local fonts
  and their license are included; the page makes no external requests.
- `status.json`, `config.json`, `progress.log`: checkpoints, frozen protocol and
  content-free progress. Exceptions in one case are recorded and later cases
  continue. Failed/ungraded answers are not converted into invented zero scores.
- Separate child directories under `results/pipelines/`: complete API responses,
  tool/retrieval traces and detailed solve/grade timings for each leaf.

The comparison reports its paired sample size and ungraded coverage. Scores on
papers used to choose a configuration are exploratory; freeze the selected
configuration and evaluate it on held-out papers before claiming generalization.

Course slides are indexed once per source/encoder version. Query/evidence caches
are shared; answers and grades are condition-specific. Missing course vectors
may be prepared ad hoc on CUDA. The calculator and web branches were merged
explicitly; the `harness-v1` branch was not merged. Legacy calculator-check IDs
retain their meaning; web-specific variants use `harness-web*` to avoid the
branches' conflicting `harness-v2` names.

Web search sends model-selected generic concept queries to DuckDuckGo, through a
client that carries no Swiss AI credentials. A local verbatim-overlap filter
blocks quoted question/course material and records the blocked-query fallback.
This is a conservative text heuristic, not a proof that paraphrases contain no
private information. Search snippets remain untrusted solver inputs; solutions
and rubrics are never supplied to the search tool. Local calculator expressions
run through the existing restricted evaluator.

Explicitly unsupported tokenizer endpoints reuse hashed capability evidence
across payloads within an execution. Each payload retains a separate preflight
checkpoint. Supported endpoints still tokenize each changed payload; strict
preflight never uses this fallback. HTTP 429/413 and transient errors are not
cached as model capabilities.

## Continue after a budget repair

Use a fresh matrix ID with `--recover-from <previous-matrix-id>` to retain
successful matching solve calls across a budget-code repair. This validates the
same baseline configuration, sources, references, model cohort, combinations,
module settings and execution settings. Old files stay unchanged; the new run
records the old configuration/code hashes and reused call artifact hashes.
Each reused request must match the exact question packet, prompt, model and
input candidate. Old text-only fallbacks are not substituted for a different
full image candidate. Failed/incomplete calls run anew. Ordinary `--resume`
still requires identical code/configuration; it never ignores source hashes.

When `/tokenize` is explicitly unavailable, use the largest published/evidenced
output allowance and let admission validation supply a correction if needed.
Cache deployment output/context ceilings per endpoint/model and each constraint
`output <= context - validation_input` for the exact full request identity.
All observed constraints apply; a later reply never erases an earlier layer's
restriction. Changed prompts, images or tool settings require their own evidence.
Successful `usage.prompt_tokens` is kept for metrics only: in the observed
service it disagreed with admission counts for identical requests. No discarded
one-token inference probes are made. A successful first request is the actual
solver answer. New inputs can still require a first admission calibration; known
same-input constraints and deployment caps are reused. No question text or image
is truncated to make the output allowance fit. Frozen per-run plans retain
original proof hashes for strict resume even as newer constraints are learned.

Example (same four conditions/settings as the interrupted experiment):

```bash
AI_SCIENTIST_GPU_IMAGE=ai-scientist-d-mtec:harness-budget-fixed \
  docker --context default compose -p ai-scientist-d-mtec \
  -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml \
  run --rm --no-deps -T ai-scientist \
  python -m ai_scientist_harness.matrix_cli \
  --run-id paper1-four-budget-fixed-20261104-001 \
  --recover-from paper1-four-optimized-20261104-001 \
  --from-runs qpaper-001 --papers 1 --models all \
  --combinations calc+web+rag calc web rag \
  --api-key-count 2 --requests-per-minute-per-user 15 \
  --concurrency 30 --request-timeout 600
```

Reports retain total solver usage for reused and new components. Live execution
request counters count new starts only; do not treat carried-over tokens or
latencies as newly incurred work. Reused cold/warm preparation is likewise not
part of a cold-start benchmark.

## Streaming scheduling and recovery

Selected conditions run concurrently through one shared Execution. Each question
keeps its sequential solve/tool/format dependencies. Once all question units for
one model and condition finish, its aggregate is checkpointed and grading starts
without waiting for other models or conditions. Grades use frozen model ordering,
so anonymous submission IDs remain stable regardless of completion order.
Final PDF compilation runs outside the request event loop. Shutdown cancels and
drains owned tasks before releasing run locks; incomplete requests stay preserved.

The shared ceiling remains 15 HTTP starts/minute per independent user key, with
30 total in-flight requests. Solvers, judges, tokenizers and remote retrieval all
use it. Ready work may fill available capacity; slow provider replies can still
leave a tail after independent work is exhausted. Retrieval query extraction and
course evidence preparation are shared across concurrent conditions.

A code change requires a fresh recovery run. Recovery follows only the explicit,
hash-verified ancestor chain, reusing matching successful call checkpoints from
their actual origin. It also preserves successful grades when answers, guide and
judge match; failed/incomplete calls and ungraded results can be retried. Old runs
are read-only. Incremental model aggregates never publish the final paper marker.

Timing fields for solving and grading can overlap and must not be added together.
`total_wall_seconds` remains the raw overall duration; `solving_wall_seconds`
ends when the solver graph finishes, `grading_wall_seconds` covers the streaming
grading interval, and `grading_finalize_wall_seconds` covers the final merge and
compilation. Awake-time conversion remains deferred to the results layer.

## Local progress dashboard

Every matrix CLI invocation starts its own independent low-priority process
observer after validating and freezing the run configuration. It maintains
`results/matrices/<run-id>/live.html` and `snapshot.json` every 15 seconds; the
page refreshes every 10 seconds. Shutdown stops the observer and writes a final
snapshot, including partial/failed coverage. It never overwrites `report.html`.
`watcher.log` holds sanitized observer diagnostics. No extra inference calls or
API credentials are needed. Python package installs include the monitor, pipeline
view, JavaScript/CSS, local fonts and license, so teammates do not need a separate
copy of this chat's dashboard scripts.

For a Docker run, host journal access is needed for verified awake timing. Run
the matrix with `--no-live-monitor` and use the host observer below, so only one
observer publishes the dashboard. The host observer also keeps the legacy
diagnostics URL updated. Without journal access, elapsed time and ETA remain
unavailable; the dashboard never substitutes wall time. Observed question counts
come from content-free `Harness started` events for single-paper runs; the
`--questions` assumption is used only before those events or for multi-paper views.

The host-side watcher is independent of the solver container. It performs no
inference, never opens response-body files, and publishes only whitelisted
operational counts and timing metadata. It lowers its CPU priority, reads the
container log once per snapshot, and decodes at most the newest 60 attempt
metadata files for the Gantt. The 15-second sampling interval requires no credentials
or extra API quota. `--once` produces a single snapshot instead.

```bash
ionice -c 3 .venv/bin/python scripts/monitor_harness.py \
  --run-id paper1-four-budget-fixed-20261104-001 \
  --container paper1-harness-budget-fixed-20261104-001
```

Open `results/diagnostics/<run-id>-monitor/index.html`. It reloads locally every
10 seconds; snapshots are sampled every 15 seconds (normally under 30 seconds
end-to-end while the machine is awake). The snapshot timestamp and collection duration are visible; stale
snapshots are flagged. If Docker becomes unavailable, the last good page is
preserved. Each successful refresh atomically replaces the same `snapshot.json`
and `index.html`; it creates no timestamped snapshot versions. Chart axis labels
identify elapsed minutes, model/question/stage rows and generation starts/minute.
The watcher exits after publishing the container's terminal state.
The same observer also publishes `results/matrices/<run-id>/live.html` and its
snapshot beside the final report. `--beside-report` publishes only there.
Stopping the watcher does not stop the solver. The dashboard currently targets
one paper; `--questions` defaults to 20 until the observed question count is logged.
The model table lists readable active question labels (for example Q2 or Q16.1),
call stages and queue/reply states, plus the latest question call. Several question
branches can be active for one model. Labels are extracted only from fixed task
headers in component configuration; drafts and question bodies are not inspected.
Non-numeric labels and semantic suffixes are not published. Component identities
are checked against this matrix before display, and terminal calls leave the
active list. Calls still in preparation may not yet be visible. The Gantt includes
the same labels where available. No solver restart or extra API request is needed.
It reports call activity, completed question-unit events, and model/condition
grading separately. Overlapping cases retain separate grading rows; a finished
partial condition is distinct from a fully complete condition. Its
ETA divides remaining question units by the last ten awake minutes of explicit
unit completions in unfinished conditions, with a 15–100% allowance for slow tails
and grading. Extra tool calls and reused API replies cannot count as finished
units. ETA is unavailable without recent unit completions or while only final
grading/reporting remains; it is still low confidence until full conditions finish.

The configuration cards open a pipeline view. Select a numeric question/subpart
ID, then optionally one model, to inspect Prepare → Solve → Tools/follow-up →
Format → Question result → Model grade. The model and active/unfinished question
filters and expanded question persist across refreshes, scoped to the run.
Question text, answers and grading content are never included.

Each configuration shows verified finished/answered/unanswered question-unit
counts and current grading separately from API call counts. Historical partial
results come from the explicit hash-verified recovery ancestry's operational logs;
for example, a saved grade remains visible as prior evidence while this run
verifies its checkpoint. Prior successful calls are marked as available, not
counted as newly executed or as completed question units. Only explicit unit
completion events advance question progress. Grading is for the whole model/paper,
so the repeated Model grade node is not an independent judge call per question.

The observer reads only fixed task headers to derive numeric labels and joins
those labels to opaque completion-event hashes. It checks deterministic membership
against this run and its verified ancestors, never opens response bodies, and
retains only sanitized metadata. A changed historical configuration proof preserves
the last published snapshot instead of displaying unverified history. Local tool
execution has no separate live event; the tools node shows observed follow-up
calls. Waiting/unobserved stages are explicit rather than guessed from call counts.

The Gantt time-window selector offers last 5 minutes, last 15 minutes, last hour
and total elapsed time; its selection persists across refreshes where local browser
storage is available. The chart still uses the newest 60 completed attempts to keep
observation overhead bounded.

The dashboard includes light and dark themes; light mode uses a white background.
The theme button saves its preference locally across automatic refreshes, falling
back to the system theme when no preference is saved. Poppins regular and semibold
are bundled locally from Google Fonts with their SIL Open Font License; viewing
the dashboard makes no font/CDN request. Font assets are copied beside the page
once per watcher startup, with no snapshot history.

Bundled font sources (retrieved 2026-11-04):

- [Poppins regular, Latin WOFF2](https://fonts.gstatic.com/s/poppins/v24/pxiEyp8kv8JHgFVrJJfecg.woff2)
- [Poppins semibold, Latin WOFF2](https://fonts.gstatic.com/s/poppins/v24/pxiByp8kv8JHgFVrLEj6Z1xlFQ.woff2)
- [Poppins license](https://github.com/google/fonts/blob/main/ofl/poppins/OFL.txt)

Elapsed time, chart axes and the recent-throughput/ETA calculation count awake
time only. The observer subtracts suspend/hibernate intervals confirmed by the
local system journal; it never guesses sleep from quiet API logs. If the journal
cannot be read, awake timing and ETA are marked unavailable. Historical raw
request timings and the running benchmark remain unchanged.
