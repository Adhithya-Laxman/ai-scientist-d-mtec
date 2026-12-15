# AI Scientist: D-MTEC

Benchmark of large language models on D-MTEC course exams for the ETH Data
Science Lab, Project 22. Results are grouped **by course** (see
[Courses and exam papers](#courses-and-exam-papers)). The repository contains
three parts:

1. **Baseline.** Each model first solves a whole exam paper in one request.
   Eligible context or output failures, and evidenced truncated streams, can
   fall back to question batching (`question-batched-baseline-v1`). Batching
   keeps the shared instruction and formula pages, and its results are reported
   separately from whole-paper results. A frozen grading guide and an LLM judge
   then grade the answers.
2. **Harness.** The same papers are solved question by question with tools:
   calculator, web search and course-material retrieval (RAG). Optional C3
   question targeting and optimized "Practice Coach" policies build on top.
3. **Evaluation and reporting.** Matched comparisons, coverage, cost and
   dashboards.

Harness and baseline use the same frozen grading guide and judge. That alone
does not make their scores comparable. Compare only matched cells (same model,
paper and question, graded in both), and state the differences in input
protocol, resources and interventions (see
[How to report numbers](#how-to-report-numbers)).

**Current code.** This guide follows the maintained source on `main`, including
shared baseline quotas and stable evaluator identities for each tool combination.
Historical runs keep their own frozen code and settings in `config.json`; updating
this checkout does not change or restart them.

All data, results and credentials stay local and are never committed (see
[Rules](#rules)).

## Contents

- [Courses and exam papers](#courses-and-exam-papers)
- [How the pipeline fits together](#how-the-pipeline-fits-together)
- [Repository map](#repository-map)
- [Try it offline](#try-it-offline)
- [Setup](#setup)
- [1. Baseline](#1-baseline)
- [2. Harness conditions](#2-harness-conditions)
- [3. Practice Coach (optimized policies)](#3-practice-coach-optimized-policies)
- [4. Results, dashboard and evaluation](#4-results-dashboard-and-evaluation)
  - [How to report numbers](#how-to-report-numbers)
- [Rules](#rules)
- [Tests](#tests)
- [Documentation index](#documentation-index)
- [License](#license)

## Courses and exam papers

Results are reported per course. Exam papers keep their number from the
canonical paired list (the "global paper number" used by `--paper`,
`--global-papers` and the results dashboard). Always name a paper together with
its course, for example "Econometrics (papers 4, 5)".

| Course | Dashboard label | Retained exam papers |
|---|---|---|
| Accounting for Managers | Course 1 | 1 |
| Econometrics | Course 2 | 4, 5 |
| Economic Growth, Cycles and Policy | Course 3 | 6, 7 |
| Introduction to Marketing | Marketing | 11 |
| Macroeconomics | Macroeconomics | 12, 13, 15, 16, 17, 18 |
| Market and Games | Course 4 | 19 |

- This is the retained cohort: 13 exam papers in six courses.
- Other papers in the paired list are not part of the retained results. Some
  were used during development, failed preparation or have no terminal baseline.
- The course groups match `COURSES` in `dashboard/experiments.py`.
- Supported commands can still run other papers, but new live runs need the
  owner's agreement on scope first.

## How the pipeline fits together

![Architecture: preparation, coaching and selection, exam execution, grading and reporting](docs/architecture/architecture-final.png)

Read the diagram from top to bottom: prepare and freeze inputs; optionally coach
and select policies on practice; run baseline or harness; grade and compare saved
answers. The extra unused-practice study evaluates frozen policies without
changing their ranks. This is a schematic overview, not evidence that every
historical run completed every stage.

- Solvers see questions and only the resources allowed by their condition.
  Reference solutions and rubrics go only to rubric authoring and grading.
- Every run freezes its sources, model cohort, prompts, code hashes and
  settings. `--resume` continues the same run. A changed setup needs a new run
  ID, usually with `--recover-from` to reuse matching successful work.
- Transport failures and missing grades stay visible as failures, not scores of
  zero. Genuine unanswered responses follow the frozen scoring policy.

## Repository map

| Path | What it contains |
|---|---|
| `src/ai_scientist/` | Baseline pipeline: preparation, model adapters (`models/`), the shared runner and rate limiter (`runner.py`), rubric authoring and grading (`pipeline.py`, `autograding.py`), results storage, CLI (`ai-scientist`). |
| `src/ai_scientist_harness/` | LangGraph harness: question-wise solving (`stage.py`, `graph.py`, `prompts.py`), tools (calculator, web search), course RAG, the condition matrix (`matrix.py`, `matrix_cli.py`), C3 question context, recovery, and the Practice Coach optimizer (`optimizer*.py`). |
| `src/ai_scientist_eval/` | Evaluation and reproducibility: shared record format, matched comparison with bootstrap intervals, coverage, cost, HTML report ([docs/EVALUATION.md](docs/EVALUATION.md)). |
| `dashboard/` | Streamlit results dashboard (`dashboard/app.py`). |
| `scripts/` | Command-line entry points (baseline, harness, recovery, RAG preparation, data transfer). |
| `docs/` | Design notes and detailed guides ([index](#documentation-index)). |
| `tests/` | Synthetic unit tests. No real data, credentials or live endpoints. |
| `config/` | Example deployment-limits file. |
| `compose*.yaml`, `Dockerfile` | Docker setup, including Qdrant for RAG and an optional GPU profile. |

## Try it offline

From the repository root, these commands generate invented results, compare them,
and write an HTML report. They need only Python 3.11+ — no keys, private data,
scoring toolkit or model calls.

```bash
export PYTHONPATH=src
python3 -m ai_scientist_eval fake results/eval/demo
python3 -m ai_scientist_eval evaluate results/eval/demo/c3-review.jsonl \
  --reference results/eval/demo/baseline.jsonl
python3 -m ai_scientist_eval.report results/eval/demo/report.html \
  results/eval/demo/baseline.jsonl results/eval/demo/c3-review.jsonl
```

Open `results/eval/demo/report.html` in your browser. These are synthetic examples,
not reproduced exam scores. To run the real pipeline, continue below.

## Setup

Use Linux, macOS or WSL2 with Git and Python 3.11+. Native Windows users should
follow [Windows/Docker setup](docs/WINDOWS_DOCKER.md). Remote model calls and the
restored-cache RAG path need no GPU.

### 1. Install the project

Install `uv` using its [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).
The Linux/macOS standalone installer is:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Follow the installer's PATH instructions, then check `uv --version`. If you
already have a working installation, skip the installer.

Clone the repository, then run every command from its root:

```bash
git clone https://github.com/Adhithya-Laxman/ai-scientist-d-mtec.git
cd ai-scientist-d-mtec
uv --version
uv sync --locked --extra test --extra toolkit --extra harness --extra dashboard
.venv/bin/python -m ai_scientist --help
```

Already in a checkout? Skip `git clone` and `cd`.
If `uv --version` fails with a Snap permission error, fix that host installation
before continuing; the project environment has not been installed. The lockfile
must remain unchanged. Do not sync an environment used by an active run.

Chrome/Chromium is also needed for answer-PDF rendering. Complex DOCX inputs need
LibreOffice. The [Docker setup](docs/WINDOWS_DOCKER.md) supplies these system tools;
Python dependencies alone do not install them.

### 2. Get the scoring toolkit

From this repository root, create the sibling checkout used for validation and
compilation (requires access to the supervisor's repository):

```bash
git clone --branch openai-compatible-endpoints \
  https://gitlab.ethz.ch/adevos/command_line_scoring.git ../command_line_scoring
git -C ../command_line_scoring checkout be82e05
```

`be82e05` is the tested revision recorded in the [Docker guide](docs/WINDOWS_DOCKER.md).
For a historical reproduction, use the toolkit revision recorded in that run's
private handoff instead. Preserve an existing toolkit checkout rather than
cloning over it or switching it while a job is using it.

### 3. Restore the private inputs

A Git clone contains code, not the dataset or saved results. Ask the owner for
the private handoff archive and restore it into a **fresh checkout**, following
[TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md). Do not overwrite an active checkout.

| What you want to do | What you need in addition to code |
|---|---|
| Start a baseline | Question/solution pairs and the paired-paper whitelist `data/pipeline/hardcoded/tree-605b7493.json` (or your own `--papers-file`) |
| Run the cached harness | Frozen baseline results, `results/diagnostics/team-handoff-plan.json`, RAG caches and restored Qdrant vectors |
| Inspect historical results | The private results snapshot and its required data/cache stores |
| Start course coaching | A prepared private study manifest; see the [coaching guide](docs/PRACTICE_COACH_RUN_FLOW.md) |

Placing PDFs under `data/organized/` alone does not provide the whitelist, frozen
rubrics or cached retrieval state. A data-only symlink does not restore saved
results or Qdrant vectors. Avoid sharing a writable data tree between independent
experiments; use the handoff restoration workflow.

### 4. Configure live services only when needed

For model calls, create a local, gitignored `.env` with your own authorized key:

```dotenv
SWISSAI_RESEARCH_API_KEY=YOUR_OWN_KEY
# Optional additional independent credential, selected with --api-key-count:
# SWISSAI_RESEARCH_API_KEY2=YOUR_SECOND_KEY
```

An exported shell key takes precedence over `.env`; unset an old value first.
Never commit keys or copy someone else's credentials.

For course RAG, start Qdrant and restore its vectors as described in the handoff:

```bash
docker compose -f compose.handoff.yaml up -d qdrant
```

Qdrant listens at `http://localhost:6333` (inside Compose: `http://qdrant:6333`).
Starting an empty service does not restore the frozen retrieval cache.

**Request limits.** Baseline CLI, retry, pilot, coach and held-out entry points
coordinate credentials through `data/rag/rate_limits/` in the same checkout.
Tokenization and completion calls share that allowance. Keep each key at no more
than 15 starts/minute; five distinct keys permit a combined ceiling of 75, not
promised throughput. Some commands default to a lower rate. Concurrency is a
separate in-flight limit. Separate clones or machines have separate quota files:
do not use the same key concurrently across them without a shared limiter.

### 5. Choose your next step

- **New experiment:** preview the baseline selection below, agree the paper/model
  scope, then use a new run ID. Live commands consume provider quota.
- **Historical results:** restore the private snapshot and open the dashboard;
  do not replay archived launch scripts or edit frozen configs.
- **Resume:** repeat the original command with `--resume` and unchanged settings.
  Recovery with changed code/settings uses a new run ID and the workflow-specific
  `--from-run` or `--recover-from` option described below.

## 1. Baseline

Whole-paper baseline for selected papers of the paired whitelist: preparation,
rubric freezing, solving, automatic grading, toolkit export and report.

```bash
# Preview Accounting for Managers (paper 1): no model calls
.venv/bin/python scripts/run_papers.py --run-id accounting-001 --paper 1 --models all

# Start the same selection only after agreeing scope
.venv/bin/python scripts/run_papers.py --run-id accounting-001 --paper 1 --models all --run
# Econometrics (papers 4, 5)
.venv/bin/python scripts/run_papers.py --run-id econometrics-001 --papers 4 5 \
  --models all --concurrency 6 --request-timeout 600 --run
```

The numbers are global paper numbers from the table above. These examples show
the syntax only. The retained baselines already exist; check the scope with the
owner before starting new live runs.

- Leave out `--run` to preview the selection only. Add `--resume` with
  identical options after an interruption.
- Recover failed or partial papers in a new run:
  `scripts/retry_papers.py --from-run <run> --run-id <new> --run`.
  Without `--run`, it only previews.
- The same stages are available through the CLI:
  `ai-scientist pipeline {preprocess,baseline,grade,all} --run-id ... --models all --remote-tokenizer`.
- Whole-paper requests that hit eligible context or output failures, or an
  evidenced truncated stream, are retried as question batches. Report the
  whole-paper and batched profiles separately.
- Output: `results/pipelines/<run-id>/` contains `report.html`, `scores.csv`,
  `status.json`, `progress.log`, frozen guides and grades. Raw requests and
  responses are in the linked `results/pipe-*` runs.

All options, recovery rules, exit codes and the legacy interactive and offline
human-marking workflows are in
[docs/BASELINE_REFERENCE.md](docs/BASELINE_REFERENCE.md). See also
[docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md).

## 2. Harness conditions

Question-wise solving of finished baseline papers, graded with the same frozen
guide and judge. The team benchmark uses four conditions:

| Condition | Calculator | Web search | Course retrieval (RAG) |
|---|---|---|---|
| `calc+web+rag` | yes | yes | yes |
| `calc` | yes | no | no |
| `web` | no | yes | no |
| `rag` | no | no | yes |

`--combinations all` runs all eight tool subsets, including `none`, the
question-wise control without tools. If a paper has no matching course material,
`calc+web+rag` runs as calc+web and records `rag_status: unavailable`.

**C3 question context (`--harness-c3`)** is a separately recorded condition. It
is recorded in the config as `question_context: c3-literal-v2`, and run names
get a `-c3` suffix. It adds:

- an outline of all question labels and their answer types;
- verified first-word quotes that point the solver to the right printed question;
- the whole paper for papers of six pages or fewer, and earlier sibling parts
  and shared pages for longer papers;
- answer examples that match the question type, plus an instruction to describe
  drawings in words;
- figure descriptions for text-only models.

C3 and non-C3 runs cannot be mixed in one resume or recovery chain. Details:
[docs/HARNESS_C3.md](docs/HARNESS_C3.md).

**GPU-free runner (normal team path).** It uses the restored, frozen RAG vectors
and stops before solving if any cache is missing. Run the preflight first. It
makes no model calls.

```bash
# Macroeconomics (paper 13)
.venv/bin/python scripts/run_cached_harness_matrix.py \
  --plan results/diagnostics/team-handoff-plan.json --global-papers 13 \
  --run-id my-c3-001 --harness-c3 --qdrant-url http://localhost:6333 --preflight

.venv/bin/python scripts/run_cached_harness_matrix.py \
  --plan results/diagnostics/team-handoff-plan.json --global-papers 13 \
  --run-id my-c3-001 --harness-c3 --combinations calc+web+rag calc web rag \
  --api-key-count 1 --concurrency 30 --requests-per-minute-per-user 15 \
  --request-timeout 600 --qdrant-url http://localhost:6333
```

- `--global-papers` takes several numbers. They run one after another as
  `<run-id>-paper<N>`.
- `--models` restricts the run to a subset of the frozen parent cohort. The
  default is all models.
- **Same code and settings after an interruption:** repeat the command with
  `--resume`.
- **Changed code or settings, or retrying failures:** use a new `--run-id` with
  `--recover-from <old-run-id>-paper<N>`. Matching successful calls and grades
  are reused, and failed or incomplete ones run again. `--resume` alone does not
  retry failures.
- **On a GPU machine:** `scripts/run_harness_matrix.py` (or
  `python -m ai_scientist_harness.matrix_cli`) takes `--from-runs` and
  parent-local `--papers` and can compute new visual embeddings.
- **Single harness strategies on a baseline run:**
  `scripts/run_harness.py --run-id ... --from-run <baseline> --first 10`
  ([docs/HARNESS.md](docs/HARNESS.md)).
- **Output:** `results/matrices/<run-id>/` contains:
  - `matrix.csv`: one row per condition, paper and model, with the baseline
    score, the change and the failure category;
  - `report.html`;
  - `live.html`: the live progress page;
  - `config.json`, `status.json` and `tree.json`.

  Per-condition pipelines are in `results/pipelines/`.

Course RAG preparation and the GPU path:
[docs/COURSE_RAG.md](docs/COURSE_RAG.md),
[docs/HARNESS_MATRIX.md](docs/HARNESS_MATRIX.md).

## 3. Practice Coach (optimized policies)

A bounded search over harness policies, run per course:

1. Synthetic practice questions are generated.
2. Coaching rounds edit the role instructions of each workflow (tool subset,
   with or without review).
3. Candidates are selected on separate held-out practice questions.
4. The three frozen top policies are then evaluated on the course's exam papers.

Exam grades never feed back into the search.

```bash
.venv/bin/python -m ai_scientist_harness.optimizer_course_command \
  --repo "$PWD" --manifest <manifest.json> --run-id <study-id>
# continue after interruption:
.venv/bin/python -m ai_scientist_harness.optimizer_course_command \
  --repo "$PWD" --run-id <study-id> --resume
```

Selection and later evaluation are kept apart:

- **Selection:** the held-out selection questions rank the candidate policies.
  This fixes the top three, H1–H3.
- **Later evaluation:** unused practice questions are run afterwards. They test
  the already-frozen ranks and never re-rank or adopt policies.
- **Coverage:** incomplete preparation or evaluation stays visible as a coverage
  gap.

The earlier single synthetic study with a one-paper pilot is
`python -m ai_scientist_harness.optimizer_command --repo ... --run-id ...`.
Checkpoints, resume rules and course groups are in:

- [docs/PRACTICE_COACH_RUN_FLOW.md](docs/PRACTICE_COACH_RUN_FLOW.md)
- [docs/HARNESS_OPTIMIZATION_DESIGN.md](docs/HARNESS_OPTIMIZATION_DESIGN.md)
- [docs/README_HYBRID_TOOL_SEARCH_IMPLEMENTATION.md](docs/README_HYBRID_TOOL_SEARCH_IMPLEMENTATION.md)

<details>
<summary>Advanced: historical one-off and recovery commands</summary>


The final results also used these bounded, one-off commands. They are kept so
the saved results can be traced back to the code that produced them. Commands
marked **CLI** are started with
`.venv/bin/python -m ai_scientist_harness.<module> --help`; the others are
called by those commands. None of them re-tunes a frozen policy.

| Module | Type | Purpose |
|---|---|---|
| `heldout_followup` | library | Frozen three-policy validation on unused practice cases; never tunes policies. |
| `coverage_completion` | CLI | Targeted recovery of missing exam cells after the original runs exit. |
| `coverage_capacity` | CLI | Resume a stopped coverage run with new scheduling capacity, same IDs. |
| `pilot_queue` | CLI | Sequential exploratory exam pilots from frozen course candidates. |
| `pilot_followup` | library | Wait for course selection, then run its best regular exam policy. |
| `pilot_retry` | CLI | Explicit extra pilot attempts; keeps the parent run and grades saved answers. |
| `pilot_answer_recovery` | CLI | One explicit cell recovery: grades saved answers, solves only proven answer gaps. |
| `baseline_answer_repair` | library | Explicit bounded baseline repair: grades saved text, solves only selected gaps. |
| `pilot_grading_audit`, `pilot_audit_report`, `pilot_audit_followup` | CLI | Separate blind grading audit; never adopts its grades. |
| `optimizer_course_retry` | CLI | One explicit retry pass over failed outcomes of every course and workflow. |
| `optimizer_course_continue`, `optimizer_course_quality_repair`, `optimizer_course_repair_feedback` | library | Separately pinned question-quality repair and continuation for courses; never changes the study core. |
| `additional_courses` | CLI | Prepare and coach the courses of papers 11–18. |
| `additional_exam_followup` | CLI | Run the selected exam policies for those courses once. |
| `additional_course_repair` | library | Use the remaining practice-case allowance of the added courses. |
| `question_source_cleaning` | CLI | Finite source-cleaning pass; keeps originals and stops if a question is lost. |
| `preparation_recovery` | CLI | Bounded, human-authorized recovery of failed preparation. |

Related scripts: `scripts/optimizer_quality_episode.py`
(pinned coordinator for the question-quality repair) and
`scripts/optimizer_quality_fullstage.py` (read-only paper history collection,
also used by the tests).

</details>

## 4. Results, dashboard and evaluation

**Results dashboard.** This is the single maintained dashboard. It shows
baselines, harness runs, the Practice Coach H1–H3 policies and coverage. It is
local only and exports only numbers.

```bash
.venv/bin/python -m streamlit run dashboard/app.py --server.address 127.0.0.1 \
  --server.port 8773 --server.headless true --browser.gatherUsageStats false
```

Open <http://127.0.0.1:8773/>. See
[docs/RETAINED_RESULTS_DASHBOARD.md](docs/RETAINED_RESULTS_DASHBOARD.md).

The dashboard is the reference view for the retained course results:

- it groups results by course;
- it applies verified recovery overlays and keeps baseline supplements, pilots
  and held-out runs separate.

**Evaluator (`ai_scientist_eval`).** It turns finished matrix runs into
per-question records and compares two harness versions on exactly matched
model × question pairs. It reports:

- the change in score, with a 95% bootstrap interval;
- wins and losses;
- coverage, with the reason for each missing grade;
- cost per stage;
- a self-contained HTML report.

It reads results only and makes no model calls.

```bash
.venv/bin/python -m ai_scientist_eval.from_results results results/eval/matrix-export
.venv/bin/python -m ai_scientist_eval evaluate results/eval/matrix-export/c3-branch__calc-web-rag.jsonl \
  --reference results/eval/matrix-export/baseline.jsonl
.venv/bin/python -m ai_scientist_eval.report results/eval/matrix-report.html \
  results/eval/matrix-export/baseline.jsonl results/eval/matrix-export/c3-branch__calc-web-rag.jsonl \
  --provenance results/eval/matrix-export/provenance.json
```

Use a **new export directory**: old `c3-branch.jsonl` files are not rewritten or
removed. Each combination always has its own file, even in a single-case matrix:
`calc` → `c3-branch__calc.jsonl`, `web` → `c3-branch__web.jsonl`, and
`calc+web+rag` → `c3-branch__calc-web-rag.jsonl`. Choose a file that was actually
exported; do not combine different policies under one label.

**Scope of the evaluator.**

- `from_results` reads **matrix run directories** only (`results/matrices/<id>/`
  with `matrix.csv`). By default it reads `final-c3-calc-web-rag-r1-paper*`.
- `--pattern` selects other matrix runs. It does not make the evaluator ingest
  newer pilots, Practice Coach evaluations or baseline supplements, and it does
  not apply the dashboard's recovery overlays.
- Use it for matched comparisons of matrix runs and for reproducibility checks.
- For the retained course results, use the dashboard.

Full description: [docs/EVALUATION.md](docs/EVALUATION.md).

### How to report numbers

- Group results by course (see the table above), and name papers with their
  course.
- Compare only matched cells: same model, paper and question, graded in both
  versions.
- State what differs between the compared versions, besides the shared guide and
  judge:
  - input protocol (whole paper or question batches, question by question);
  - resources (tools, course material, datasets);
  - interventions.
- **Econometrics (papers 4, 5):** these used a combined intervention: raw data
  with OLS tools. Keep them separate from the frozen policy comparisons. Do not
  present them as an OLS-only or RAG-only gain.
- Report coverage next to every score. A missing grade is not a zero.
- Scores on papers that were used to design or select a configuration are
  development evidence. Claims of generalization need held-out papers.
- Elapsed time counts awake time only, the same way for baseline and harness.
  Provider latency is a separate measure.
- External reference data (Artificial Analysis) stays separate from our exam
  scores and is attributed with its date.

Presentation rules: [docs/BENCHMARK_PRESENTATION.md](docs/BENCHMARK_PRESENTATION.md).

## Rules

- **No data or results in git.** `data/`, `results/` and `.env` are gitignored.
  Share results only as private archives inside the team.
- **Do not read exam content into an LLM chat.** Coding assistants work with
  counts, hashes and synthetic tests only. The full data boundary and agent
  rules are in [AGENTS.md](AGENTS.md).
- **Never edit frozen runs or their configs.** Resume with identical settings,
  or recover into a new run ID.
- **Use your own keys.** Keep within 15 starts per minute per key, and run one
  coordinated job per key.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Tests build their own temporary repositories and synthetic papers. HTTP and time
are mocked. The DOCX visual test is skipped when LibreOffice is not installed.

## Documentation index

| Topic | Document |
|---|---|
| Baseline pipeline: all options, recovery, legacy and human-marking workflows | [BASELINE_REFERENCE.md](docs/BASELINE_REFERENCE.md) |
| Pipeline design (diagram) | [SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md) |
| Model limits and tokenizers | [MODEL_LIMITS.md](docs/MODEL_LIMITS.md) |
| Handoff, restoring the data snapshot, four conditions, GPU-free running | [TEAM_HANDOFF.md](docs/TEAM_HANDOFF.md) |
| Dataset export and frozen-reference protocol | [HARNESS_BENCHMARKING.md](docs/HARNESS_BENCHMARKING.md) |
| LangGraph harness and single strategies | [HARNESS.md](docs/HARNESS.md) |
| Condition matrix, recovery, live progress page | [HARNESS_MATRIX.md](docs/HARNESS_MATRIX.md) |
| C3 question context | [HARNESS_C3.md](docs/HARNESS_C3.md) |
| Course RAG | [COURSE_RAG.md](docs/COURSE_RAG.md), [COURSE_RAG_ARCHITECTURE_REVIEW.md](docs/COURSE_RAG_ARCHITECTURE_REVIEW.md) |
| Web search tool | [WEB_SEARCH.md](docs/WEB_SEARCH.md) |
| Practice Coach / optimizer | [PRACTICE_COACH_RUN_FLOW.md](docs/PRACTICE_COACH_RUN_FLOW.md), [HARNESS_OPTIMIZATION_DESIGN.md](docs/HARNESS_OPTIMIZATION_DESIGN.md), [README_HYBRID_TOOL_SEARCH_IMPLEMENTATION.md](docs/README_HYBRID_TOOL_SEARCH_IMPLEMENTATION.md), [HYBRID_IMPLEMENTATION_ACCEPTANCE.md](docs/HYBRID_IMPLEMENTATION_ACCEPTANCE.md) |
| Evaluation and reproducibility | [EVALUATION.md](docs/EVALUATION.md) |
| Results dashboard | [RETAINED_RESULTS_DASHBOARD.md](docs/RETAINED_RESULTS_DASHBOARD.md) |
| Presentation and statistics rules | [BENCHMARK_PRESENTATION.md](docs/BENCHMARK_PRESENTATION.md) |
| Storage of images and payloads | [PROOF_STORAGE.md](docs/PROOF_STORAGE.md) |
| Runtime performance review | [RUNTIME_PERFORMANCE_REVIEW.md](docs/RUNTIME_PERFORMANCE_REVIEW.md) |
| Windows and Docker | [WINDOWS_DOCKER.md](docs/WINDOWS_DOCKER.md) |
| Research notes | [docs/research/](docs/research/) |

## License

The repository code and documentation are licensed under the [MIT License](LICENSE).
Private datasets, exam papers, reference solutions, model results and credentials
are not covered by this license. Third-party dependencies retain their own licenses.
