# Current harness benchmarking handoff

This is a private continuation snapshot, not a public dataset or a completed
benchmark. Its manifest records the snapshot window and source revision. The
owner's running experiments continue while the archive is made; a later owner
result is not automatically present in this copy.

## Start here

1. Transfer the ZIP through the project's approved private channel. Never upload
   it, the database, or the restored files into an LLM chat or public repository.
2. Clone the private source repository at the recorded commit. Restore into a
   fresh checkout, using the transfer script described below.
3. Use your own authorized API keys. No credentials or per-key quota state are
   included. Do not reuse somebody else's account or count one account as two
   independent users.
4. Agree a non-overlapping paper assignment with the owner before making live
   requests. Paper1 is finished with partial results. Papers3–7 are reserved for
   the owner's sequential queue; paper2 failed preparation. Do not replay the
   archived launch/supervisor scripts automatically.
5. Inspect `results/diagnostics/team-handoff-plan.json` locally. It maps the
   canonical hardcoded paper numbers to exact frozen baseline parents and their
   **parent-local** paper numbers. Only `ready: true` entries have the required
   successful preparation, frozen rubric, terminal baseline and grading artifacts.
6. For RAG without a GPU, run the cache-only preflight first. Prepared paper pages
   do not imply all question-specific retrieval queries have been prepared.

The plan is private operational metadata. A coding assistant may maintain the
scripts and read sanitized counts, but must not open questions, course content,
references, rubrics, answers, scores, raw responses or manifests in its context.
Authorized local runtime code may process those artifacts without printing them.

## Contents and restoration model

| Entry | Contents |
|---|---|
| `HANDOFF_MANIFEST.json` | Snapshot window, required GitHub revision, coverage, counts and exclusions. |
| `SHA256SUMS` | SHA-256 for every other ZIP entry. |
| `repository/data/` | Organized inputs, frozen prepared documents and required data caches. |
| `repository/results/` | Baselines, rubrics, answers, grades, comparison reports, dashboards and provenance. |
| `rag-cache-and-vectors.db` | Native RAG files and frozen course/query/image vectors with Qdrant settings and payloads. |

**The ZIP contains data and results only.** Get source, runner scripts, this guide,
Compose configuration and the scoring toolkit from the private GitHub repositories.
No application code, source patches, toolkit copy, model weights, launch scripts,
process state or older handoff ZIP is included.

The `.db` is a transport database, not a replacement retrieval engine. The restore
script materializes native cache files into their original repository-relative
paths and uploads the saved vectors to a local Qdrant service. It does not call
an embedding model, OCR engine, solver or grader. Course collections, query-vector
collections and question-image collections are all included.

Database tables are `metadata`, `files`, `file_chunks`, `links`, `collections` and `points`.
File and point blobs are losslessly zlib-compressed with individual SHA-256
proofs. Native JSON checkpoint bytes are preserved, not regenerated. Encoder weights and their Hugging Face cache are excluded. Frozen vectors are
sufficient for the cached runner; new embeddings require separate owner preparation.

Credentials, per-key rate-limit files, locks/PIDs, temporary files and older
handoff archives are excluded. Provider deployment-budget observations are
included because they describe deployments rather than user credentials.
Captured live logs/CSV files may end at a prefix. Files created after their tree
was scanned may be absent. The archive is explicitly not atomic across live runs.

### Restore on a fresh teammate machine

Use Linux/WSL2 or another supported POSIX environment: the shared scheduler uses
POSIX file locks. Native Windows Python is not supported by this runner. A local
GPU is unnecessary for the cache-only path. Use Python3.11+ and the repository's
locked environment. From a fresh source
clone at the manifest revision:

```bash
uv sync --locked --extra harness --extra toolkit
```

For a consistent Linux runtime with Chromium/LibreOffice and the locked Python
dependencies, the base Docker runner also works without a GPU. After restoring
the checkout, build and run it with the
CPU-only service definition (omit `compose.gpu.yaml`):

```bash
docker compose -p teammate-handoff -f compose.yaml -f compose.handoff.yaml build ai-scientist
docker compose -p teammate-handoff -f compose.yaml -f compose.handoff.yaml up -d qdrant
docker compose -p teammate-handoff -f compose.yaml -f compose.handoff.yaml run --rm -T \
  ai-scientist python -m scripts.run_cached_harness_matrix \
  --plan results/diagnostics/team-handoff-plan.json --global-papers 8 \
  --run-id teammate-alex-001 --api-key-count 1 \
  --combinations calc+web+rag calc web rag --qdrant-url http://qdrant:6333
```

Use `http://qdrant:6333` inside this Compose network and
`http://localhost:6333` for a host-side restore or Python runner. Use the same
chosen endpoint/configuration when resuming that run. This base image does not
install the optional CUDA/vision dependency extra; cached retrieval needs no
encoder weights loaded into memory.

Pull the recorded source revision from GitHub. The transfer helper, cached runner,
`compose.handoff.yaml` and this guide belong in GitHub, not the private data ZIP.
Clone the scoring toolkit as the sibling `../command_line_scoring` and retain its
frozen hashes. Source code and private benchmark data must stay separate.

Start a **fresh** CPU-only vector service. Qdrant does not require CUDA:

```bash
docker compose -p teammate-handoff -f compose.handoff.yaml up -d qdrant
```

The service is bound to localhost, with telemetry disabled. Use a different
project name/port if another Qdrant instance is already running; update the
endpoint in subsequent commands consistently.

Verify and restore, replacing the example archive path:

```bash
.venv/bin/python scripts/transfer_harness_snapshot.py verify \
  --archive /private/transfer/organized-data-results-only.zip

.venv/bin/python scripts/transfer_harness_snapshot.py restore \
  --archive /private/transfer/organized-data-results-only.zip \
  --repo "$PWD" --qdrant-url http://localhost:6333
```

The restore refuses differing existing files and unrelated existing collections.
Identical files are retained. An interrupted vector restore can resume against
the same database: its local restore marker binds the work to that database's
SHA-256. Do not delete the marker and overwrite a different experiment. Source
data and results are restored under paths ignored by the GitHub checkout.

Allow enough free space for the compressed ZIP, native extracted data, temporary
database extraction and Qdrant's own storage. Copying vectors avoids inference
but Qdrant may still rebuild its local search index. Stored vector values and
payloads are transferred; bit-identical approximate-neighbor ordering after an
index rebuild is not guaranteed. Archive/database sizes and
external SHA-256 values are supplied beside the final archive.

### Credentials

Create a new ignored `.env` locally. Never paste its real contents into a chat:

```dotenv
SWISSAI_RESEARCH_API_KEY=YOUR_OWN_AUTHORIZED_KEY
# Only when a second independently limited user is authorized:
SWISSAI_RESEARCH_API_KEY2=SECOND_USERS_AUTHORIZED_KEY
```

All Swiss endpoints share the same persistent per-key limiter, including
tokenizers, solvers, judges, embeddings and rerankers. The agreed setting is
15 HTTP starts/minute per independent user, concurrency30, timeout600 seconds,
maximum verified output allowance and bounded retries. Two independent keys
permit 30 starts/minute combined; concurrency is not a rate allowance. The owner's three-key allocation is15+15+10 HTTP starts/minute (40 combined), configured with `Execution(..., credential_rates=[15,15,10])`. Distinct per-key limits are enforced by the same persistent limiter; live monitors distinguish this worker's rate from the shared workspace ceiling. Do not
run uncoordinated processes on different machines with the same key: local quota
files cannot coordinate separate hosts. Keep LangSmith/LangChain content tracing
disabled.

## The four benchmark conditions

| Condition | Calculator | Web | Matching-course retrieval |
|---|---|---|---|
| `calc+web+rag` | Yes | Yes | Yes |
| `calc` | Yes | No | No |
| `web` | No | Yes | No |
| `rag` | No | No | Yes |

Each condition produces independent question-wise answers for the same frozen
model cohort, then uses the same frozen guide and judge. The model cohort has
28 models in the current series; inherit it with `--models all` rather than
rediscovering models. The rubric is frozen before solving and never passed to
solvers, calculator tools, web search or the course index. Original whole-paper
plain baselines remain distinct from the question-wise harness protocol.

For calculator/web branches the graph produces a draft, bounded tool/follow-up
calls and a structured final answer. Tool-free branches use a structured call.
The four matrix conditions have no review/revision loop. Older `harness-v1`
checker variants and the other four feature subsets are separate experiments;
`--combinations all` would run eight leaves and is not the requested four-case
protocol.

Conditions share one execution scheduler. As a model's complete answer set
finishes, its grading can overlap other solver branches and other conditions.
The report must not add overlapping solving and grading intervals as elapsed
time. Preserve raw timing and use journal-confirmed awake elapsed consistently
for baseline and harness comparisons; unavailable historical corrections are
unknown, not wall-time estimates.

## Running without a GPU

Remote solvers/graders, calculator and web search run without local CUDA. Course
retrieval over restored vectors also runs on CPU. However, the normal matrix
entry point constructs `LocalVisualEncoder`, which checks CUDA even before an
uncached embedding is needed. For a GPU-free teammate use
`scripts/run_cached_harness_matrix.py` instead. It supplies the original frozen
encoder descriptor without importing/initializing PyTorch or an encoder model.

The cache-only runner preserves the four configurations and refuses missing
visual embeddings. It does not substitute CPU inference, a different encoder or
text-only RAG. New text-embedding/reranking requests, when necessary, still use
the existing approved remote endpoints and the same quota limiter.

In particular, question-text vectors use the approved **Qwen3-Embedding-8B API**.
Teammates can use that API with their own keys; no local GPU is required for it.
The frozen visual space comes from local **Qwen3-VL-Embedding-2B**. These are two
different encoders and vector spaces. Text API vectors must not be inserted into
the visual collection as a substitute. This handoff includes the owner's
precomputed visual query vectors so that both retrieval spaces remain available.

Owner-side preparation uses `scripts/prepare_handoff_queries.py`: the `queries`
stage reuses saved pages and copies literal per-question queries under the same
frozen author/settings; the `vectors` stage fills matching text and visual query
caches and checks each paper with the GPU-free preflight. It neither solves
questions nor regenerates rubrics. Reserve the single GPU before its visual
stage; do not run a second encoder alongside an active GPU experiment.

**Preparation coverage:** the complete library preparation records
18 courses and74 question-paper page caches, but these are not74 complete plain
baselines or74 frozen question-query sets. The canonical paired list contains
29 papers;25 have a matching terminal baseline. At the initial handoff preflight,
only one of those25 had frozen question-specific RAG queries. The owner therefore
started `team-query-cache-20261105-001` to prepare the missing literal queries and
both text/visual query-vector spaces for all25 (362 question queries).

**Full RAG coverage is22 papers, not25.** Papers3–5 lack eligible matching-course
context; the owner approved recording RAG unavailable. All19 papers available for
teammate assignment have matching frozen course indexes. Six papers (1,3–7) remain
reserved for the owner. The four other canonical papers lack a terminal baseline
and are not available for this continuation.

When matching course context is absent, the requested `calc+web+rag` case runs
with calculator and web only. Its state and CSV keep the requested `combination`
and record `effective_combination: calc+web`, `rag_status: unavailable`.
Reports split these fallback results from true RAG results, and the live dashboard
shows the requested → effective configuration. Other mixed RAG cases retain their
remaining tools as well. A RAG-only case remains `rag_unavailable`, without an
invented score. Provider failures or invalid indexes do not trigger this fallback.
The configuration freezes `missing_context_policy`; changed policy requires a new
run ID. Existing runs and historical results are preserved.

The first CPU-only check proved **query-cache readiness only** for25 sets; the
corrected full preflight also validates course-index hashes and local vector
collections. Its content-free proof is
`results/diagnostics/team-handoff-full-preflight.json`. No NVIDIA device or local
encoder import is needed for the cached runner. Missing query/index caches remain
an error and require owner preparation; there is no silent CPU or text-only
fallback. Re-check if source preparation, encoder revision or queries change.
Owner query generation took1,133.797 journal-verified awake seconds; query-vector
preparation took92.122 awake seconds. These are not solving/grading timings.

Run a preflight with no API keys or model requests:

```bash
.venv/bin/python scripts/run_cached_harness_matrix.py \
  --plan results/diagnostics/team-handoff-plan.json --global-papers 8 \
  --run-id teammate-alex-001 --qdrant-url http://localhost:6333 --preflight
```

`8` is an example assignment; select only a `ready: true` paper agreed with the
owner. This prints numeric readiness counts, not document contents. The output distinguishes `query_vectors_ready` from full `gpu_free_ready`.
Missing course context is reported as RAG unavailable and does not block the
other conditions. A nonzero exit means another preparation gap or integrity failure. Supply that
content-free result to the owner; do not rebuild every course index or change
encoder revision on your own.

### Automatic answer-format recovery

When a harness solver exhausts its structured-answer attempts, the pipeline now
sends its last received candidate text and allowed question ID to the frozen
judge as a formatter. This is enabled by default. It uses the existing bounded
schema attempts and shared API limiter; formatting requests are recorded
separately as `answer-format-repair`. The formatter receives no question pages,
course material, solutions or grading rubric. It must preserve the candidate's
answer, reasoning and citations, including incorrect answers. Missing answers,
conflicting question IDs and invalid repaired output remain failures. Transport
and tokenizer failures do not trigger this content repair.

`ai_scientist_harness.format_recovery.recover_formats` applies the same operation
to a completed harness pipeline under a fresh run ID. It verifies saved component
hashes, reparses accepted historical responses first, preserves successful grades,
repairs only rejected saved final responses, and regrades newly complete model
submissions. It never runs the solver again or overwrites the parent. A fresh benchmark recovery may change independent credentials and their rate allocations while still requiring matching sources, cohort, prompts, rubric and other execution settings. A paper
with unresolved missing answers still remains ungraded under the existing policy.

Matrix runs publish `api-phase.json` with `complete: true` after all selected
cases have finished their API work. Queue launchers may then start the next
paper while local PDF/report compilation finishes. Container exit still marks
full completion; an API-phase marker does not prove a finished report.

When preflight succeeds, run all four conditions:

```bash
.venv/bin/python scripts/run_cached_harness_matrix.py \
  --plan results/diagnostics/team-handoff-plan.json --global-papers 8 \
  --run-id teammate-alex-001 --api-key-count 1 \
  --combinations calc+web+rag calc web rag \
  --concurrency 30 --requests-per-minute-per-user 15 \
  --request-timeout 600 --qdrant-url http://localhost:6333
```

Several assigned global numbers can be supplied; they run sequentially under
separate matrix IDs `<run-id>-paper<N>`. Global numbering here is the canonical
paired list, not alphabetic order of every PDF and not a parent's local number.
The private plan performs that mapping. Use the complete four-condition command
for the team's primary benchmark, including both RAG-containing conditions.

On a GPU-equipped machine the existing native entry point remains available:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_harness_matrix.py \
  --from-runs BASELINE_PARENT --papers PARENT_LOCAL_NUMBER \
  --run-id teammate-gpu-001 --models all \
  --combinations calc+web+rag calc web rag \
  --api-key-count 1 --concurrency 30 \
  --requests-per-minute-per-user 15 --request-timeout 600 \
  --qdrant-url http://localhost:6333
```

The GPU path uses the frozen local Qwen3-VL-Embedding-2B encoder. Restored indexes
and matching image/query caches are reused; a new query may require GPU work.
Do not run the library-wide preparation command simply to start a benchmark.

## Monitoring and continuation

For each matrix use `results/matrices/<matrix-id>/live.html`. It contains the
configuration pipelines, observed question IDs, model branches, new generation
starts/successes, reused calls, explicit question-unit completions and grades.
The automatic observer refreshes snapshots and lowers its scheduling priority.
It does not call a model. If embedded/local process observation is unavailable,
the host's `scripts/monitor_harness.py` can attach to the exact run/container.

Twenty questions applies to paper1, not every paper. A formatting response or
HTTP200 is not proof of a finished question or an accepted answer. A pending
graph branch is not necessarily an in-flight HTTP request. The dashboard's
awake-time ETA requires recent explicit unit completions and includes a tail
allowance; final grading alone has no reliable ETA.

Use the same ID with `--resume` only when code, parents, cohort, sources, limits,
conditions and settings match exactly. For a source/protocol/budget change use
a fresh ID with `--recover-from OLD_MATRIX_ID`; successful origins are verified
and read-only. Do not edit frozen configs or pretend changed formatter prompts
match old requests. A different key count or Qdrant URL is also a recorded config
change and may prevent strict recovery from an owner's matrix. New teammates
should normally start new assigned runs from frozen baseline parents.

Keep every completed and partial artifact. To return results, make another
private transfer snapshot with this tool and your exact source/assignment
metadata. Do not overwrite the owner's same-named run directory. Only merge
identical immutable artifacts automatically; resolve conflicting run IDs before
copying. Compare paper/model/rubric hashes and report all coverage gaps.

## Paper1 failures: what they mean

The original four conditions finished2,240 explicit question units, with1,495
usable answers and745 unanswered units. The saved-response parser recovery
recovered253 additional historical answer units, leaving492 without usable
answers. It made no new solver calls. Seven new judge generations succeeded;
34 original grades were preserved, giving41 graded and71 ungraded model/condition
results. Recovery elapsed709.258 journal-verified awake seconds. The original
matrix's274.9 awake minutes remain a separate execution interval.

Six models have usable answers for all80 question/condition units;22 have gaps.
The failures are neither uniform across all models nor explained by one question.
The private numeric audit is `results/diagnostics/paper1-failure-profile.json`.
Examples from its original error metadata: one deployment had80 tokenizer404
failures, another had59 transport failures, and others predominantly produced
answers rejected by the structured-output contract. These are operational
reliability observations, not proof that the model lacks the subject knowledge.

Report separately: valid-but-wrong answers; complete valid answers; JSON/schema
rejection; truncation; unsupported input; tokenizer/provider/transport failure;
and ungraded model results caused by incomplete answer sets. A missing model
grade is not a score of zero. An optional failure-inclusive success metric can
count operational failures in its denominator, but label it separately from
rubric accuracy on graded/matched cases. Do not silently change score policy.

## Recent15 commits in this snapshot

| Commit | Change and practical effect |
|---|---|
| `e788bb1` | Repairs unambiguous malformed JSON string values, envelope/fence presentation and missing optional answer metadata; preserves validation and scoring. |
| `8e6f964` | ETA uses explicit question-unit completions rather than extra tool/format calls. |
| `0dc771b` | Packages live dashboards beside matrix reports and starts the observer automatically. |
| `d3f7ab1` | Distinguishes terminal partial reporting from verification during a recovery. |
| `ab00939` | Adds configuration/question/model pipeline views and verified recovery history. |
| `77c12d2` | Tracks overlapping conditions and explicit completed question units. |
| `e8a776a` | Streams grades as individual model answer sets finish. |
| `5c33d1a` | Records the deferred requirement for awake-only baseline/harness result reporting. |
| `ed54ab6` | Corrects awake-only elapsed time in monitoring. |
| `f1ef581` | Retains Gantt time-window selection across refreshes. |
| `2820807` | Adds light/dark themes and readable Poppins styling. |
| `6cadec8` | Associates module calls with questions and improves monitor freshness. |
| `5f800f5` | Shows readable numeric question labels without private question text. |
| `f2059c3` | Introduces the low-priority local operational dashboard. |
| `82bb2ea` | Documents maximum-output calibration, admission and recovery policy. |

The source and helper scripts are obtained from GitHub. The owner's active
container retains its pinned image; do not change an active run's source.
Synthetic tests cover file/vector round trips, secret exclusion,
conflict/path/hash rejection, cache-only preflight and refusal of encoder inference.
No real-data inference tests were used to validate these helpers.

The parser still rejects invalid schemas, missing question answers, duplicate
keys, nonfinite constants, multiple objects and ambiguous malformed strings.
Optional `unit`/`limitation` default to empty strings; native boolean/numeric
answers remain valid. It does not guess IDs, invent answers, relax rubric scores
or turn provider failures into zeros. See `docs/HARNESS_BENCHMARKING.md`,
`docs/HARNESS_MATRIX.md`, `pipeline_prompts.py`, `_strict_json` and `_answers` for
the implementation and contracts.

## Re-export and vector API references

The transfer uses Qdrant's documented local
[scroll API](https://api.qdrant.tech/api-reference/points/scroll-points) with
payloads/vectors included, then recreates collection vector settings and uploads
the stored points. It validates collection counts before/after capture and row
hashes during restore. The same service version1.19.1 is pinned for teammates.

```bash
.venv/bin/python scripts/transfer_harness_snapshot.py export \
  --repo "$PWD" --qdrant-url http://localhost:6333 \
  --output-dir /private/transfer/NEW-UNUSED-SNAPSHOT-DIRECTORY
```

Export makes no model calls and changes no baseline, answer, rubric or active run.
It scans source `.env`/credential environment values only inside its process to
refuse accidental credential bytes in artifacts; it never prints those values.
The destination must be new. A failed transfer leaves an unpublished `.partial`
artifact for local diagnosis; only a fully hash-verified ZIP is published.

## Cleanup and dead-code verification inventory

No whole application module is certified safe to delete. The three helpers below
were verified to have no callers in tracked `src/`, `scripts/`, `dashboard/`,
`docs/`, `tests/`, `pyproject.toml`, or `compose.yaml`:

| Candidate | Approximate size | Verification & decision |
|---|---|---|
| `dashboard/experiments.py::course_boards()` | ~48 lines | Unreferenced in tracked files and configs; **retain** for compatibility/frozen-recovery safety (not removed in this pass). |
| `scripts/optimizer_quality_episode.py::active_quality_launch()` | ~10 lines | Unreferenced in tracked files and configs; **retain** for compatibility/frozen-recovery safety (not removed in this pass). |
| `src/ai_scientist_harness/coaching_exam_followup.py::prepare_exam_queues()` | ~45 lines | Unreferenced in tracked files and configs; **retain** for compatibility/frozen-recovery safety (not removed in this pass). |

Verify any external/local supervisor or cron launchers outside git before
scheduling future removal.
