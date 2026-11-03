# LangGraph harness v1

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
- **calculate**: the model writes ```` ```calc ```` blocks; `calculator.py` evaluates them
  (arithmetic, lists, comprehensions, `npv`, `irr`, annuity helpers). It walks the
  syntax tree itself and never uses `eval`/`exec`. At most 3 rounds per question.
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
| `harness-v2` | yes | yes | yes | yes |
| `harness-v2-nocalc` | yes | no | yes | yes |
| `harness-v2-nocheck` | yes | yes | yes | no (format only) |
| `harness-v2-searchonly` | yes | no | yes | no (format only) |

Run variants as separate run IDs from the same baseline run to see which step helps.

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
- Solver prompts contain question pages only, never references, rubric rules or marks.
- LangSmith/LangChain tracing would upload exam content, so the run refuses to start
  while `LANGSMITH_TRACING` or `LANGCHAIN_TRACING_V2` is enabled.

Tests: `tests/test_harness_calculator.py` and `tests/test_harness_pipeline.py`
(baseline run, then harness run, grading and comparison, with mocked HTTP and
invented papers). The latter uses `../command_line_scoring` when present, otherwise
a minimal offline stand-in for the two toolkit entry points, and needs local Chrome.
