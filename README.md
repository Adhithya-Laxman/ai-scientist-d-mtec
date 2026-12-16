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

The path is **organized inputs → setup → baseline → RAG resources → optional
coaching/selection → exam execution**. Skip coaching for a fixed-tool comparison;
the scoped coaching controller includes its own selected exam execution. The four
wrappers below use the existing Python entry points and preserve their checkpoints,
policies and finite attempts.

| Command | Purpose |
|---|---|
| `./setup.sh` | Install locked dependencies and clone the scoring toolkit if absent |
| `./run_pipeline.sh` | Preview/run a baseline, or run actual harness exam conditions |
| `./prepare_rag.sh` | Generate new embeddings, or restore the submitted cache/vector bundle |
| `./run_coaching.sh` | Run the approved course study: coaching → selection → actual exams |

Each supports `--help` and works from any working directory. Run the setup in a
fresh checkout, never in an environment used by an active job.

Start by cloning the code (skip this if you already have a checkout):

```bash
git clone https://github.com/Adhithya-Laxman/ai-scientist-d-mtec.git
cd ai-scientist-d-mtec
```

### 1. Put the dataset in place

Copy the supplied **organized folder** to `data/organized/`. Use a real local
copy, not a symlink or hard links to another experiment. Example layout:

```text
ai-scientist-d-mtec/
├── setup.sh
├── run_pipeline.sh
├── prepare_rag.sh
├── run_coaching.sh
└── data/
    ├── organized/
    │   ├── questions/
    │   │   └── Accounting for Managers/
    │   │       ├── exam01.pdf                 # example filename: replace it
    │   │       └── exam02.pdf                 # example filename: replace it
    │   ├── solutions/
    │   │   └── Accounting for Managers/
    │   │       ├── exam01-solutions.pdf       # example filename: replace it
    │   │       └── exam02-solutions.pdf       # example filename: replace it
    │   ├── rubrics/                          # optional; do not assume a course rubric exists
    │   ├── needs_review/                     # not released solver/reference inputs
    │   └── context/
    │       └── Accounting for Managers/
    │           └── lecture-notes.pdf         # example filename: replace it
    ├── pipeline/
    │   └── hardcoded/
    │       └── tree-605b7493.json             # actual private paired-paper list
    └── rag/                                  # generated RAG/request caches
```

The directory names and paper-list filename above match the Desktop dataset
copy. Exact PDF filenames are deliberately illustrative: replace them with your
actual filenames; do not expect `exam01.pdf` to exist. The rubric directory has
no supplied Accounting course rubric in this copy. Only include `--rubric` when
you actually have that file. Other courses use their existing directory spelling,
including `Market and games/` (lowercase `games`). The first subfolder beneath
`questions/` determines the course; its name must match the folder beneath
`context/`. A PDF directly under `questions/` gets course `unassigned`, so it
cannot retrieve from `context/Accounting for Managers/`. Keep exam solutions and
rubrics outside `context/`; do not index them as solver resources.

**For the supplied paper list, preview by number without guessing exam names:**

```bash
# Run after software setup. This is a preview; no model calls.
./run_pipeline.sh baseline --run-id accounting-001 \
  --papers-file data/pipeline/hardcoded/tree-605b7493.json --paper 1 --models all
```

If you received **only** `organized/`, the paper list is a separate prerequisite
for numbered selection. You can instead supply explicit paths with `--question`
and `--solution`; replace the example PDF names below before running:

```bash
./run_pipeline.sh baseline --run-id explicit-001 \
  --question "data/organized/questions/Accounting for Managers/exam01.pdf" \
  --solution "data/organized/solutions/Accounting for Managers/exam01-solutions.pdf" --models all
```

Explicit paths need no old manifest or cached results. Numbered selection and
the exact input-list schema are explained below.

<details>
<summary>Optional: select several papers by number</summary>

**Using the supplied dataset:** its existing paired-paper list is
`data/pipeline/hardcoded/tree-605b7493.json`. If that file was supplied/copied into
your checkout, preview entries 1 and 2 with this exact filename:

```bash
./run_pipeline.sh baseline --run-id batch-001 \
  --papers-file data/pipeline/hardcoded/tree-605b7493.json --papers 1 2 --models all
```

The file must actually exist locally. Git does not include this private mapping,
and copying `organized/` alone does not create it. The command above previews
selection only; it makes no model calls.

**If the mapping was not supplied:** create `data/pipeline/hardcoded/` and save
your explicit pairs as `data/pipeline/hardcoded/tree-605b7493.json`, using the
schema below. Do not overwrite a supplied list or a frozen run's selection.
This file is **not generated automatically** by copying `organized/` or by the
baseline command. The example PDF filenames below must be replaced.

```bash
mkdir -p data/pipeline/hardcoded
```

```json
[
  {
    "questions": "data/organized/questions/Accounting for Managers/exam01.pdf",
    "solutions": "data/organized/solutions/Accounting for Managers/exam01-solutions.pdf"
  },
  {
    "questions": "data/organized/questions/Accounting for Managers/exam02.pdf",
    "solutions": "data/organized/solutions/Accounting for Managers/exam02-solutions.pdf"
  }
]
```

`questions` and `solutions` are required. Add `rubrics` only when a supplied
rubric file exists, using its actual relative path. All paths are relative to
this checkout. Entry order defines `--paper 1`, `--paper 2`, etc. After saving
that file, use:

```bash
./run_pipeline.sh baseline --run-id batch-001 \
  --papers-file data/pipeline/hardcoded/tree-605b7493.json --papers 1 2 --models all
```

The actual input filename is `data/pipeline/hardcoded/tree-605b7493.json`.
The CLI does not supply a second file named `papers.json` or `manifest.json` at
`data/` root. Once selection succeeds, it creates a **different output** at
`data/pipeline/paper_sets/<run-id>/papers.json` plus `selection.json`; these are
saved run artifacts, not the initial paired-paper list.

Do not rename input files without updating their list. Explicit paths avoid this
extra mapping entirely.

</details>

### 2. Install software once

Use Linux/macOS/WSL2, Git, Python 3.11+, a working [uv installation](https://docs.astral.sh/uv/getting-started/installation/),
Chrome/Chromium and LibreOffice. On Ubuntu, install the system tools first:

```bash
sudo apt-get update
sudo apt-get install git curl chromium-browser libreoffice-writer libreoffice-impress
curl -LsSf https://astral.sh/uv/install.sh | sh
# Follow the installer's PATH instructions, then:
uv --version
./setup.sh
./setup.sh --check
```

`setup.sh` runs `uv sync --locked` with test/toolkit/harness/dashboard extras. It
clones `../command_line_scoring` on `openai-compatible-endpoints` at tested
revision `be82e05` if absent; GitLab access is required. An existing toolkit is
left unchanged: use its recorded revision when reproducing a historical run.
It does not install system packages, change keys, copy datasets or call models.
`--check` checks the installed software without downloads.

If Snap-installed `uv` or Chromium fails on your host, fix that system
installation first; use the [Windows/Docker guide](docs/WINDOWS_DOCKER.md) for the
container alternative. GPU RAG preparation additionally needs Docker Engine,
NVIDIA Container Toolkit and a CUDA-capable GPU. The wrappers report missing
prerequisites; they do not run privileged installers automatically.

### 3. Configure your credentials

Create a private `.env` in the checkout root and set your own authorized key:

```dotenv
SWISSAI_RESEARCH_API_KEY=YOUR_OWN_KEY
# Additional independent keys, only if your command/profile needs them:
# SWISSAI_RESEARCH_API_KEY2=YOUR_SECOND_KEY
# SWISSAI_RESEARCH_API_KEY3=YOUR_THIRD_KEY
```

```bash
chmod 600 .env
```

An exported shell key overrides `.env`; unset an old value first. The wrappers
never source `.env` as shell code or print keys. `data/`, `.env` and `results/`
are ignored by Git.

## Run the whole build and run flow with one command

With the dataset, software and API keys configured above, run either command
from the repository root. Both start the same **new single-paper end-to-end run**;
choose the version appropriate to your image setup.

**Build the GPU image first, then run the full flow:**

```bash
./run_pipeline.sh all \
  --run-id accounting-flow-001 \
  --papers-file data/pipeline/hardcoded/tree-605b7493.json \
  --paper 1 --models apertus-v1.5-70b
```

**Reuse an existing GPU image without building:**

```bash
./run_pipeline.sh all --skip-build \
  --run-id accounting-flow-001 \
  --papers-file data/pipeline/hardcoded/tree-605b7493.json \
  --paper 1 --models apertus-v1.5-70b
```

Use `--skip-build` with your existing GPU image and installed dependencies. Omit
it to build the image first. This mode runs the current checkout's application
source in the GPU container, starts its isolated Qdrant, and makes model calls.
It requires the same NVIDIA/Docker setup as RAG generation and three configured
Swiss AI credentials for the existing coaching panel.

The stages run in order:

1. Baseline: preprocessing, solving and grading for the selected paper/models.
2. RAG: prepare/reuse vectors for that paper and its matching course only.
3. Coaching: generate six coaching and six held-out selection cases; coach on
   the first split, freeze the top three on the second, then evaluate those
   frozen policies on the original exam automatically.
4. Fixed-tool harness: run `calc`, `web`, `rag` and `calc+web+rag` separately.
   These are additional tool comparisons, separate from the coached policies.

Practice uses the existing six-family panel; exam solvers use `--models` from
the baseline. Course materials must be eligible and match the paper's course.
Keep solutions and rubrics outside the course-material folder.

A failed or partial stage stops the flow before the next one starts. Progress
and verified stage receipts are in `results/workflows/accounting-flow-001/`.
Child IDs are `accounting-flow-001-baseline`, `-rag`, `-coaching` and `-harness`.
This creates its own baseline; it does not migrate the earlier interrupted
standalone coaching run.

To resume this same full flow, repeat the command with `--resume`:

```bash
./run_pipeline.sh all --skip-build \
  --run-id accounting-flow-001 \
  --papers-file data/pipeline/hardcoded/tree-605b7493.json \
  --paper 1 --models apertus-v1.5-70b --resume
```

Completed stages are hash-checked and skipped. An incomplete child resumes with
its original ID and finite allowances; interrupted starts are never reset.
Changed source/options or exhausted allowances still stop honestly. The four
individual scripts remain available for running stages separately below.


### Running stage by stage
### 4. Run the baseline

After previewing the selection, start the full preparation → solving → grading
pipeline by adding `--run`:

```bash
./run_pipeline.sh baseline --run-id accounting-001 \
  --papers-file data/pipeline/hardcoded/tree-605b7493.json --paper 1 --models all --run
```

To resume, repeat the **same command** with `--resume`. Keep the source, models,
flags and code unchanged. Look under `results/pipelines/accounting-001/` for
`status.json`, `progress.log`, `scores.csv` and `report.html`. A running process
is not proof all grades succeeded; inspect the final coverage and failure counts.

### 5. Prepare or reuse RAG embeddings

**Baseline without tools does not need RAG.** Choose exactly the path you need:

| Your inputs | Action |
|---|---|
| Only `organized/`, no embeddings | Generate a new library below; GPU and provider calls required |
| A submitted verified handoff containing caches, vectors and source mappings | Restore it; do not regenerate document embeddings |
| Changed documents, chunks or encoder identity | Generate the affected embeddings as a new configuration; do not alter frozen historical caches |

Generate text and image embeddings for course materials **and question papers**:

```bash
./prepare_rag.sh generate --run-id rag-library-001 \
  --api-key-count 1 --workers 2 --concurrency 30
```

This wraps the existing `scripts/prepare_rag_library.py`: it builds a GPU image,
starts a checkout-specific Qdrant container/volume, indexes eligible
`data/organized/context/` and PDF/DOCX question papers, and caches outputs under
`data/rag/`. It does not index the solutions folder or run the optional exam
benchmark. Text vectors use the approved remote embedding endpoint; image
vectors use the local encoder. Allow space for the image, model weights and
vector caches. Once the matching image is built, `generate --skip-build ...`
reuses it. Repeating preparation reuses valid cached embeddings.

Progress: `data/rag/library_runs/rag-library-001/{status.json,progress.log}`.
A failed item remains failed; a completed process alone is not full coverage.

**Reuse the submitted bundle instead:** start in a fresh checkout with its
matching source revision and installed dependencies. Place the delivered
`organized-data-content-harness.zip` under the ignored `results/handoffs/`
directory first; the archive is not included in Git or in `organized/`:

```bash
./prepare_rag.sh reuse --archive results/handoffs/organized-data-content-harness.zip
```

This wraps `scripts/transfer_harness_snapshot.py restore`. It restores verified
data/results/cache artifacts and Qdrant vectors with **zero model calls**. An
organized-only delivery cannot follow this reuse path. Raw vector arrays alone
are insufficient: the bundle must include chunk/source mappings, encoder
identities and the required cache metadata/collections. Restoring into an
already-used checkout can fail on conflicting files; do not overwrite them.

Reuse starts CPU-only Qdrant on `http://localhost:6335`; set `QDRANT_PORT` if that
port is occupied. Generation keeps Qdrant private to its Docker network. Docker
projects, volumes and default GPU image names are unique to each checkout path.
Neither wrapper stops/prunes other projects. New target queries may still need
embedding/reranker calls; prepared page vectors do not guarantee every future
question query is cached. Full details: [COURSE_RAG.md](docs/COURSE_RAG.md).

### 6. Optional: coach, select, then run coached exams

For one paper, reuse its completed baseline directly:

```bash
./run_coaching.sh --from-run accounting-apertus-001 --paper 1 \
  --run-id accounting-apertus-coaching-001
```

To resume the stopped run above while retaining saved progress:

```bash
./run_coaching.sh \
  --from-run accounting-apertus-001 \
  --paper 1 \
  --run-id accounting-apertus-coaching-001 \
  --resume
```

Use `--resume` only after the first launch, with the same arguments and code.
Saved calls and consumed attempts are retained. This command includes selected-policy
exam evaluation; it does not queue the separate fixed-tool harness comparison.
An interrupted in-flight call remains spent without a saved response. The
controller advances past `retry_budget_exhausted` to the next remaining attempt
within that role's original finite allowance; it never replays the interrupted
request. Exhausting every role attempt still fails. Source identities remain
pinned: a run started before a code fix needs a verified compatible continuation,
not edited checkpoints or reset budgets.

`--paper 1` selects the first paper inside that baseline run. The command generates
separate coaching and selection practice sets from the course name, freezes the
top three policies using selection practice, then runs those policies on the exam.
Exam questions, solutions and grades are never used to generate practice or coach
policies. Your baseline and its frozen grading guide are preserved.

Practice uses the existing six-family model panel, DeepSeek coach and Qwen judge;
exam evaluation uses the baseline's model cohort (Apertus only in this example).
The existing three-key execution profile applies. This can still be a substantial
study even when evaluating one paper. Optionally add `--topics "cash flow" "cost allocation"`
to specify course topics; never paste exam questions or answers into this flag.
Without it, practice generation uses the course name as its topic blueprint.

Without `--rag-index`, this study selects non-RAG policies. To include RAG, supply
`--rag-index` with the actual relative path of an existing approved course index;
it is verified before model work. Resume with identical arguments plus `--resume`.
Study checkpoints are under `results/optimizers/<run-id>/`; the three selected
exam runs are under `results/pipelines/<run-id>-paper1-<policy-hash>/`.

The existing multi-course study command remains available with
`--manifest` and the supplied approved version-two manifest. That historical mode
still requires its original fixed roster, baseline pins and source mappings;
`organized/` alone is not that manifest. Inspect both modes with:

```bash
./run_coaching.sh --help
```

The wrapper invokes `optimizer_course_command`: it coaches on development
practice, selects and freezes the top policies on separate practice, **then runs
the actual exam pilots automatically**. There is no second manual launch of the
same exams. It uses the controller's existing three-key profile and finite
allowances; the wrapper does not change them. Study checkpoints/summary are under
`results/optimizers/<run-id>/`. Historical multi-course pilots use
`results/optimizer-pilots/`; single-paper exams use `results/pipelines/` as above.
Complete coaching is not complete exam grading.

### 7. Run the actual harness exams

**If you ran optional coaching above, its selected exam pilots run automatically.**
The command below runs a separate fixed-tool comparison; it does not apply the
coached H1–H3 prompt edits. Skip it unless you also want that comparison.

For a fixed-tool run, first finish the baseline and prepare/reuse its RAG resources:

Use a baseline from this same checkout. A run with only `config.json` is not
ready: preprocessing must publish its frozen guide, and the baseline must
publish `results/pipelines/<baseline-id>/scores.csv`. If those files are missing,
finish/resume the original baseline with its original flags plus `--resume`;
do not delete its checkpoints or start the harness yet. The wrapper checks for
the parent config and scores before starting Docker. Existing score files are a
prerequisite, not proof that every baseline model graded successfully; check the
baseline's final coverage too.

```bash
./run_pipeline.sh harness --from-runs accounting-001 --papers 1 \
  --run-id accounting-harness-001 --combinations calc web rag calc+web+rag \
  --api-key-count 1
```

This is the real exam-solving and grading stage, not just embedding preparation.
Here `--papers 1` is the first paper **inside the baseline run**, not global paper
1. Results appear under `results/matrices/accounting-harness-001/` and its child
pipelines. Repeat with `--resume` only under unchanged code/options.

For **restored, complete caches**, use the CPU cache-only runner. Replace
`RESTORED_BASELINE_ID` with a baseline actually included in the submission:

```bash
./run_pipeline.sh cached-harness --from-runs RESTORED_BASELINE_ID --papers 1 \
  --run-id restored-harness-001 --preflight
# If preflight passes, repeat without --preflight to solve and grade.
```

Preflight makes no model calls and blocks on missing required caches. It does
not generate embeddings. A freshly prepared library may still need runtime
query preparation; use the full GPU path for those missing queries.

### Limits and fast checks

Baseline CLI, retry, pilot, coach and held-out entry points share credential
quota files within one checkout. Tokenization and completion calls share that
allowance. Keep each key within 15 starts/minute; five independent keys give a
75/minute ceiling, not guaranteed throughput. Separate clones have separate
quota files: do not run the same keys concurrently across them without a shared
limiter. Concurrency is a separate in-flight limit.

The wrappers do not start live model jobs during setup or `--help`. To test
routing, resume/failure behavior and the existing coaching→exam controller
without waiting for a study, run synthetic checks:

```bash
# Fast shell-routing, cache and bundle checks: no model calls
PYTHONPATH=src:tests .venv/bin/python -m unittest -v \
  test_entrypoint_scripts test_cached_harness test_handoff_queries test_harness_transfer

# Wider synthetic coaching-to-exam and RAG checks
PYTHONPATH=src:tests .venv/bin/python -m unittest -v \
  test_optimizer_course_command test_course_rag_cli
```

The shell tests use temporary files and fake external executables. They validate
orchestration, not provider availability, model quality or GPU compatibility.
The [live one-question smoke report](docs/WORKFLOW_SMOKE_TEST.md) records what
was verified with real model calls, the cache-only test and the remaining limits.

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

**GPU-free runner (restored handoff only).** These commands require the actual
`results/diagnostics/team-handoff-plan.json` from a matching private handoff. That
file is not generated by copying `organized/`. For an organized-only start, use
the setup steps above instead. This runner uses restored, frozen RAG vectors and
stops before solving if any cache is missing. Preflight makes no model calls.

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
./run_coaching.sh --help
```

For single-paper coaching, use `--from-run BASELINE --paper 1` as in setup step 6.
Historical multi-course studies use `--manifest` with the actual approved relative
path. Resume either mode with unchanged arguments plus `--resume`.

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
