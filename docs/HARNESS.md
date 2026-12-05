# Modular LangGraph harnesses

Use the [experiment matrix](HARNESS_MATRIX.md) for the integrated calculator,
web and course-RAG combinations, independent answers, paired reports and resume.

Frozen course launches, retries, performance revisions and grading audits share
source through `ai_scientist.source_store`. Each content hash identifies one
read-only object in `results/runtime-sources/objects`; original runtime paths
are hard-link references, so Python imports, existing hash manifests and exports
still work. Working source files are copied into this store, never linked to it.
Do not edit frozen files in place or make shared objects writable. A code change
requires a fresh freeze. Existing live runtimes are left unchanged.

`scripts/compact_runtime_sources.py --repo "$PWD" --apply` migrates eligible
historical source/assets while preserving file contents and their existing
hashes. It skips live/locked, excluded, external and executable snapshots, keeps
original modes/timestamps in `results/source-compaction/20261205-001`, and can
restore independent files with `--restore` (refusing changed source). Read the
saved summary for measured savings; disk growth by other workers is separate.

Optional [C3 question targeting](HARNESS_C3.md) uses `--harness-c3` for a new,
separately recorded configuration; it does not change an active frozen run.

Optional [course RAG](COURSE_RAG.md) adds the independently identified
`course-rag-v2` hybrid module (or legacy BM25 `course-rag-v1`) through
`--modules-file`. The v2 wrapper prepares matching-course materials and frozen
question evidence, preserving the baseline/grading separation.

The baseline answers a whole paper in one call. The harness answers it question by
question, lets the model use a calculator, and adds a review step. It runs **on top
of a finished baseline pipeline run** and changes only the solver: same papers (in
the same order), same model cohort, same frozen grading guides (copied and
hash-checked), same judge and toolkit. That makes `comparison.csv` a like-for-like
comparison with the baseline.

```mermaid
flowchart LR
    F[finished baseline run] -->|papers, models, frozen guides| P
    subgraph P[per paper: one branch per model x question]
        S[solve] -->|calc blocks| C[calculate locally]
        C --> S
        S --> K[check, or format]
    end
    P --> M[merge per model: same answer JSON as the baseline]
    M --> G[existing grader + judge] --> R[scores.csv, report.html, comparison.csv/.md]
```

## Run it

```bash
# install once (adds LangGraph); Docker images get it via --extra harness
uv sync --locked --extra test --extra toolkit --extra harness   # or: .venv/bin/pip install -e '.[harness]'

# first 10 papers of baseline run paired-001, every model of that run
.venv/bin/python scripts/run_harness.py --run-id harness-001 --from-run paired-001 --first 10

# interrupted? same command plus --resume (every saved call is reused)
.venv/bin/python scripts/run_harness.py --run-id harness-001 --from-run paired-001 --first 10 --resume
```

Options: `--papers 1 2 3` (numbers in the baseline run's order) instead of `--first`,
`--models qwen3.8-27b gemma4-31b` for a subset of the baseline cohort,
`--strategy` (variants below), and `--concurrency`, `--requests-per-minute`,
`--request-timeout` (default: the baseline run's settings). The API key is read
exactly like the pipeline (`SWISSAI_RESEARCH_API_KEY` or the ignored `.env`).

Outputs in `results/pipelines/<run-id>/`: `comparison.md` (per-model means and
better/same/worse counts), `comparison.csv` (one row per paper and model),
`scores.csv`, `report.html`, `progress.log`, and per paper `harness_trace.json`
(questions, calculator rounds and results, call statuses; no paper text).

## Steps

- **Question pages**: the paper's question IDs and types come from its frozen guide.
  Pages per question come from the baseline's `question_map.json` when batch recovery
  created one, otherwise from the same `QUESTION_MAP` author call. If no map can be
  made, every question gets the full paper (recorded as an adaptation).
- **solve**: free-text worked solution for one question, on its pages only.
- **calculate**: the model writes ```` ```calc ```` blocks; `calculation_tools.py` evaluates them
  (arithmetic, lists, comprehensions, `npv`, `irr`, annuity helpers). It walks the
  syntax tree itself and never uses `eval`/`exec`. At most 3 rounds per question.
  Variables persist across rounds within one question and are isolated between
  questions. Continuation prompts retain all bounded calculator and Web results.
  The scientific calculator additionally supports `poly_roots`, `poly_diff`,
  `poly_integral`, `linear_solve`, `normal_cdf` and `normal_ppf` using positional
  numeric arguments. Polynomial coefficients are highest degree first (degree
  at most 8); square systems are at most 8 by 8. Scientific calls run in a
  separate process with an 8-second wall timeout, 4-second CPU limit and 512 MiB
  address-space limit, with at most eight scientific calls per block. Results
  are numerical approximations; feasibility and statistical assumptions still
  require reasoning. SymPy is pinned in the `harness` extra. No arbitrary Python
  or symbolic string parsing is exposed to the model.
- **web search**: the model writes ```` ```search ```` blocks; `web_search.py` performs DuckDuckGo
  searches (HTML/Lite without API keys), returning titles, URLs, publication/retrieval
  dates, and relevant passages. Queries are cached deterministically by query fingerprint under
  `data/cache/web_search/`. At most 2 rounds per question. Citations are preserved in `worked_solution`
  and recorded in `harness_trace.json`.
- **check** (or **format** without the check): returns the baseline's exact answer JSON
  for that question, with the usual schema-correction retries.
- **merge**: per model, one record + state like `batching.recover_batches` (components
  link every call). If any question has no valid answer, the paper stays **ungraded**
  for that model (status `error`), the same policy as batch recovery. No zeros are made up.

| `--strategy` | per question | calculator | web search | check |
|---|---|---|---|---|
| `harness-v1` (default) | yes | yes | no | yes |
| `harness-v1-nocalc` | yes | no | no | yes |
| `harness-v1-nocheck` | yes | yes | no | no (format only) |
| `harness-v1-splitonly` | yes | no | no | no (one structured call) |
| `harness-web` | yes | yes | yes | yes |
| `harness-web-nocalc` | yes | no | yes | yes |
| `harness-web-nocheck` | yes | yes | yes | no (format only) |
| `harness-web-only` | yes | no | yes | no (format only) |

Run variants as separate run IDs from the same baseline run to see which step helps.

## Harness v2: tools, explicit checks, bounded revision

```mermaid
flowchart LR
    S[solver] -->|tool blocks| T[calculator, later web and RAG]
    T --> S
    S --> F[final answer JSON]
    F --> V[check: coverage, format, calculations, citations]
    V -->|problems, revision budget left| S
    V -->|passed or limit reached| M[merge, harness_final.json, existing grader]
```

| `--strategy` | calculator | final step | explicit checks | revisions |
|---|---|---|---|---|
| `harness-v2` | yes | model review | yes | up to 2 |
| `harness-v2-format` | yes | faithful format | yes | up to 2 |
| `harness-v2-nocalc` | no | model review | yes | up to 2 |
| `harness-v2-norevise` | yes | model review | recorded only | 0 |

`checks.py` makes no model calls and sees no grading material:

- **Coverage**: empty final answer or working, unanswerable without a reason, and printed
  sub-parts (a), (b)... with no labelled answer. Sub-parts are only checked when the
  question's text can be isolated safely. An unanswerable question with a stated
  limitation is recorded but does not trigger a revision.
- **Format**: the answer contract per question type. Representation slips ("True",
  "1,234.5 kg", "12%") are repaired locally without a model call.
- **Calculations**: pure-number equations in the working are recomputed with
  `calculation_tools.py`, allowing for displayed rounding and 0.1% relative error. A numeric final
  answer must also appear in the working. Equations with variables are not checked.
- **Citations**: `[S1]` markers must match sources a tool returned, and a solution with
  sources available must cite one. This does **not** decide whether a source really
  supports the claim. With no retrieval tool enabled this check does nothing.

Limits: at most 2 revisions, 3 tool rounds plus 1 per revision. A failed revision keeps the
earlier valid answer. Worst case per question and model is 3 solve-check cycles plus the
tool rounds and schema retries, so watch the call count in the smoke test.

**Missing answers.** If a model never returns valid JSON, the answer is salvaged from its
draft's `Final answer:` line and working. If a question still has no answer through the
model's own failure (`invalid_harness_answer`, `empty_answer`, `no_answer`,
`incomplete_answer`, `refused`), it is counted as unanswered (0 points), the paper is
graded, and `scores.csv` `fallbacks` records `harness_unanswered_questions:N`. Transport,
HTTP, budget and context failures, or a paper with no answers at all, still leave the paper
ungraded: those are not evidence about the model. **This makes v2 and v1 differ in coverage,
so report the unanswered and salvaged counts next to the scores.** v1 variants keep their
old rule.

Each paper gets `harness_final.json` (sources cited, limitations, unresolved check codes,
revisions per question) next to `harness_trace.json`. Check results are not written into
the answer's `limitation` field, because the judge reads that field.

**Solve now, grade later.** `--solve-only` saves the answers without grading. Repeat the
same command with `--resume` and without `--solve-only` to grade them. Resume needs the same
code, so do not change `src/` between the two.

### Adding a tool (web search, RAG)

Models request tools with fenced blocks, since native tool calling is not assumed across
deployments. Implement in `tools.py` and add to `REGISTRY`, then list it in a variant's
`extra_tools`:

```python
class Web:
    name, fence = "web", "web"           # the model writes ```web blocks
    instructions = "\n\nTo search, write ..."  # appended to the solver prompt
    async def run(self, requests, job):  # may also be a plain function
        return ToolOutput(passages=(Passage("text", {"kind": "web", "url": "...", "date": "2026-01-01"}),))
```

Sources are `{"kind": "web", "url", "date", "title"?}` or
`{"kind": "rag", "document", "page", "version"?}`. The loop numbers them [S1], [S2], ... per
question and drops invalid ones, recording the problem in the trace. An exception in a tool
is reported to the solver and never loses the question. **This interface is a proposal until
the web and RAG owners agree to it.**

## Cost

Per model and question: 1 solve, up to 3 calculator rounds, 1 check: typically 2–4
calls, plus remote tokenization when the baseline used `--remote-tokenizer`. With 10
papers, ~25 models and ~8 questions each this is several thousand calls; at the
global limit of 10 (max 15) request starts per minute expect many hours. Start with
`--first 1` and a few `--models`, check `comparison.md`, then scale up.

## Design notes

- Nothing in `src/ai_scientist/` changed, so the package code hashes that existing
  pipeline runs check on `--resume` are unchanged. The harness lives in
  `src/ai_scientist_harness/` and `scripts/run_harness.py`.
- Every model call is a normal `run_prepared` run with a deterministic ID through
  the shared `Execution`: rate limit, concurrency, budgets, retries, raw responses
  and resume behave exactly as in the pipeline.
- New raw wire traces use lossless `.stream.sse.gz` storage. Attempt metadata
  records `wire_response_compression`, the original-byte `wire_response_sha256`
  and compressed-file `wire_response_stored_sha256`; incomplete streams retain
  the same evidence and spent attempts. Historical traces and frozen runtimes
  retain their original format. Request images already use verified SHA-256
  references to one compressed local object per unique image.
- Solver prompts contain question pages and, when selected, permitted course
  excerpts/pages; never grading references, rubric rules or marks.
- LangSmith/LangChain tracing would upload exam content, so the run refuses to start
  while `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` is enabled.

Tests: `tests/test_harness_calculator.py` and `tests/test_harness_pipeline.py`
(baseline run, then harness run, grading and comparison, with mocked HTTP and
invented papers). The latter uses `../command_line_scoring` when present, otherwise
a minimal offline stand-in for the two toolkit entry points, and needs local Chrome.

Retrieval preparation failures block unsolved RAG/Combined cells explicitly as
`retrieval_blocked`; they are not missing-corpus conditions, graded zeros, or
solver failures. Pre-seeded checkpoints are reconciled before queue admission.
Calculator can continue, and a saved solver answer can still be graded without
retrieving again. The overall run reports `blocked` if preparation prevents
completion. Local collection health checks retry transient failures at most three
times and retain a content-free transport/status category on exhaustion.

An explicitly authorized executor repair may retain `execution_namespace` in a
new manifest so compatible successful intermediate calls keep their identities.
The repair must copy checkpoints, preserve terminal outcomes and references, and
retain spent attempts when moving an unfinished request to a new identity; this
field does not authorize resetting request budgets or replaying graded answers.

### Shared arithmetic and statistics tool

`calculation_tools.py` is the canonical bounded evaluator for arithmetic, finance,
scientific functions and OLS/HC1 regression. Every calculator-enabled paper uses
this shared implementation. `calculator.py` retains compatibility imports; the
policy key `calculator` and model fence `calc` retain their original meaning.
No-calculator policies do not receive the tool. Empirical observations require a
separate verified dataset descriptor and are never enabled by the tool name alone.

New harness/pilot configurations record `calculation_tools`: its version, function
inventory and implementation hash. Resume rejects changed tool identities through
normal frozen configuration checks. Historical runs retain their original source
hashes and are labelled as historical when no explicit tool version was recorded.
A shared version supports a consistent future protocol; it does not retroactively
make old and new tool versions equivalent. Any rerun with new functions or data
must remain a separately identified condition, retaining all scores and regressions.
