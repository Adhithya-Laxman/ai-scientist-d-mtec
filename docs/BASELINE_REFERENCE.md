# Baseline pipeline and legacy workflows: full reference

This is the detailed reference for the whole-paper baseline pipeline, recovery,
the legacy interactive workflow and the offline scoring bridge. It was the main
`README.md` until December 2026. The short overview is in the
[README](../README.md).

> **Historical reference.** Most of this text is unchanged from the old README.
> Statements that are no longer accurate are marked with **Update (9 Dec 2026)**.
> Example paper numbers show the command syntax and are not the current scope.
> The retained cohort is listed by course in the README.

## New machine setup

For Windows, follow the [Docker walkthrough](WINDOWS_DOCKER.md). The same
container also works on Linux: one image supplies Python, Chromium, LibreOffice
and the locked dependencies for this project and the separate scoring toolkit.
Start with the offline demo and synthetic tests; credentials and datasets are not
needed for those checks. No GPU is required for remote model calls.

`uv.lock` is the reproducible Python dependency lock. On a new Linux checkout with
the required system tools already installed, use
`uv sync --locked --extra test --extra toolkit`. Do not sync an environment while
a pipeline is using it. Docker installs into its own environment and leaves the
host `.venv` and active runs alone.

## One paper, then the hardcoded batch

To run every still-unassigned pair in the existing whitelist through the full
cycle, use one command from this checkout (the Docker image must already exist):

```bash
docker compose run --rm ai-scientist python scripts/run_papers.py \
  --run-id all-unstarted-001 --unstarted --models all \
  --concurrency 3 --requests-per-minute 4 --request-timeout 600 --run
```

`--unstarted` reads only the source-path metadata in prior
`results/pipelines/*/config.json` files before selecting. It excludes every question
already assigned to a launched unattended pipeline, including queued or failed
papers. A selection-only preview without a pipeline launch does not count as
started. Standalone legacy solver/wizard runs are outside this history check.
Invalid/unreadable history blocks execution instead of guessing. The selected
papers remain frozen: repeat the same command with `--resume` after interruption;
resume does not reselect based on later history. Omit `--run` for a metadata-only
preview. If all listed papers are already assigned, it exits successfully without
starting a pipeline. Missing/disallowed or duplicate sources retain their usual
skip reasons. This uses the paired whitelist; it does not discover new pairs.

Four starts per minute leaves room alongside an existing run configured for ten.
**Note (December 2026):** this baseline runner limits request starts only
within its own process (`--requests-per-minute`, at most 15 per key). It does
not use the shared quota files of the Practice Coach, held-out, pilot and
recovery commands, so a baseline run and such a job on the same key must keep
their combined rate within 15 starts per minute. Concurrency is a separate
in-flight limit and is not guaranteed throughput. Start only one new `--unstarted` selection at a
time: simultaneous launches are not atomically reserved across different run IDs.
Run recovery separately for previously failed papers. The wrapper and options
also work with `.venv/bin/python scripts/run_papers.py` on Linux. Keep the same
environment and options for resume. Compose mounts the edited script, so this
wrapper change needs no image rebuild and does not change core pipeline hashes.

`scripts/run_papers.py` uses the explicit local whitelist in
`data/pipeline/hardcoded/tree-605b7493.json`. Its 29 proposed pairs were written
from the user-supplied filename tree; document contents and actual source-file
existence were not inspected during development. The whitelist is gitignored.
The script does not discover files or guess new matches.

From the project root, run entry 1 through preparation, rubric freezing, solving,
automatic grading, toolkit export and reporting:

```bash
.venv/bin/python scripts/run_papers.py --run-id paper-001 --paper 1 --models all --run
```

After that pilot, run all whitelisted pairs with available, permitted sources:

```bash
.venv/bin/python scripts/run_papers.py --run-id paired-001 --models all --run
```

For six additional papers, select whitelist entries 2–7 in a new run. This example
allows six concurrent model requests and a 600-second read timeout per attempt:

```bash
.venv/bin/python scripts/run_papers.py --run-id batch-six-001 \
  --papers 2 3 4 5 6 7 --models all \
  --concurrency 6 --request-timeout 600 --run
```

Stop with **Ctrl+C**, wait for the shell prompt, and repeat the same command with
`--resume` to continue:

```bash
.venv/bin/python scripts/run_papers.py --run-id batch-six-001 \
  --papers 2 3 4 5 6 7 --models all \
  --concurrency 6 --request-timeout 600 --run --resume
```

For five papers omit `7` from both commands. Numbers refer to the original
whitelist; unavailable/disallowed or duplicate pairs are skipped, so check the
printed selected count. Completed preparation, model responses, recovery batches
and grades are reused; an interrupted request without a saved response must be
retried and counts toward the existing attempt limit. Keep the same paper numbers,
model selection and execution settings on resume. Use a new run ID for a different
paper set; expanding an existing frozen run is not supported.

Omitting the new execution flags preserves the original pipeline defaults, so
existing one-paper commands keep working. `--concurrency` controls in-flight model
requests, not simultaneous papers or recovery/grading loops. The global start
rate remains ten requests per minute. The read timeout is not a total wall-clock
deadline. The single-paper skip helper below is not a batch skip command.

Results are `results/pipelines/<run-id>/report.html` and `scores.csv`. Repeat the
same command with `--resume` after interruption. Each run freezes its selected
paths in `data/pipeline/paper_sets/<run-id>/papers.json`; later edits to the source
whitelist do not alter that selection. Use a new run ID to change its scope.

Progress appears live in the terminal and is saved to
`results/pipelines/<run-id>/progress.log`. It shows step starts/completions,
paper numbers and opaque IDs, model preflight and request attempts, retries,
grading, reused work, and final complete/partial/failed counts. Timestamps use
Europe/Zurich time. Resume appends to the log. Messages contain operational
metadata only, without document text, answers, grading rules, keys or provider
response bodies. Model completion is logged after its result is saved.

To follow a running job from another terminal:

```bash
tail -f results/pipelines/paper-001/progress.log
```

To skip one stalled solver in a single-paper run, first interrupt the running
pipeline with **Ctrl+C** and wait for the shell prompt. Then record the skip and
resume with exactly the original run ID, models and options:

```bash
.venv/bin/python scripts/skip_pending_model.py --run-id qpaper-001 --model apertus-v1.5-70b-fixed
.venv/bin/python scripts/run_papers.py --run-id qpaper-001 --paper 1 --models all --run --resume
```

The helper refuses active runs and finished baselines, preserves existing model
answers and configurations, and records `skipped` / `operator_skipped` with an
audit event. The skipped model stays ungraded in the final report; other saved
answers are reused and the pipeline continues through recovery and grading.
It does not change the frozen model selection or manufacture an API response.
The helper lives outside the solver package, so adding it does not change the
package code hashes checked by an existing run's resume guard.

Omit `--run` for metadata-only selection: source paths, extensions, ignored status
and file sizes are checked, without reading document contents or contacting a
model. Missing/disallowed sources and duplicate assignments are skipped and
recorded by whitelist entry number in the private `selection.json`. No valid
pairs means no execution. Supplied rubrics can be attached via each entry's
`rubrics` path or the explicit-pair `--rubric` option. Missing rubrics are generated
by the existing pipeline. Its reference-match and question-only checks happen
before solving; filename pairing is not proof of content correctness.

`--models qwen3.8-27b` selects a faster single-model pilot. `--models all` uses the
live reviewed cohort. Exit 0 means complete, 2 means partial outcomes preserved,
and 1 means setup/selection was blocked. There are no approval prompts within the
pipeline; inspect the completed report afterwards.

## Harness comparison (LangGraph)

After a baseline batch has finished, solve the same papers question by question
with a calculator and a review step, grade them with the same frozen guides and
judge, and compare with the baseline. See [docs/HARNESS.md](HARNESS.md).

```bash
.venv/bin/python scripts/run_harness.py --run-id harness-001 --from-run paired-001 --first 10
```

## Unattended full cycle

```bash
ai-scientist pipeline all --run-id pilot-001 --models all --remote-tokenizer
# Interrupted run: same command, same settings, plus --resume
```

No human approvals or marking prompts occur during this workflow. Qwen3.8-27B
authors missing rubrics from the question paper and matching reference solutions,
including difficulty-based marks, final-answer checks and method/explanation
credit. It also judges semantic criteria. Supplied rubrics retain their rules and
`RUBRICS PROVIDED` label; missing ones get `LLM GENERATED`. Every rubric freezes
before any baseline starts. Optional human review happens after the final report.
Choice labels tolerate enclosing brackets. A nonmatching choice with worked
reasoning goes to the reference judge to establish its explicit selection;
alphabetic/numeric option mappings are never guessed locally.

The stages can also run independently with the same run ID/settings:

```bash
ai-scientist pipeline preprocess --run-id pilot-001 --models all --remote-tokenizer
ai-scientist pipeline baseline --run-id pilot-001 --models all --remote-tokenizer --resume
ai-scientist pipeline grade --run-id pilot-001 --models all --remote-tokenizer --resume
```

After a finished run records grading transport failures, retry grading in a new
run while preserving its frozen guide, solver responses and successful grades:

```bash
ai-scientist pipeline grade --run-id pilot-grading-recovery --from-run pilot-001 \
  --models all --remote-tokenizer
```

Use the same paper list and settings as the parent. Source/rule changes are
rejected; new grading code is recorded with the parent config hash. Only failed
grades call the judge again. The original run stays intact, and the report labels
its parent. Normal `--resume` still requires identical code/configuration.

To recover **both failed and partial papers**, use the separate launcher. Its
default is an operational preview: it reads only run metadata and status columns,
without opening document contents, loading credentials, or making requests:

```bash
docker compose run --rm ai-scientist python scripts/retry_papers.py \
  --from-run batch-six-001
```

Run just the missing work in a new snapshot:

```bash
docker compose run --rm ai-scientist python scripts/retry_papers.py \
  --from-run batch-six-001 --run-id batch-six-retry-001 \
  --concurrency 3 --requests-per-minute 4 --request-timeout 600 --run
```

Append `--resume` to that exact command after stopping it. The parent must be
finished or stopped; its lock prevents recovery from racing an active parent.
Other independent runs can continue. No image rebuild is needed with Compose's
source mounts. On native Linux, replace the Docker prefix with `.venv/bin/python`.

Failed preprocessing is retried before solving. Successful preparation and frozen
rubrics are retained. Only unsuccessful solver models are resubmitted; a successful
solver with a failed grade goes straight to grading. Completed answers and grades
are reused, including completely finished papers in the consolidated report.
Intentional `operator_skipped` jobs stay skipped. Original run files are never
edited. Source/rule/toolkit changes are rejected, and resume requires the same
parent, recovery script, core code and execution settings. Each retry snapshot
makes one fresh bounded attempt cycle; resuming it does not reset exhausted model
attempts. Use a new recovery ID (and its latest snapshot as `--from-run`) for a
later retry of remaining failures.

The new directory `results/pipelines/batch-six-retry-001/` contains the combined
`scores.csv`, `report.html`, `report.md`, `status.json`, progress log and frozen
recovery provenance. Existing Artificial Analysis references are reused without
another API call. A persistent tokenizer/capability error or malformed model
output may remain partial; retries do not invent support or scores. Exit code 2
means failures/partials remain; 1 means the operation was blocked, and 130 means
interrupted. Grading errors recorded only as `PipelineError` in older runs cannot
be diagnosed more precisely from the metrics report alone.

The default scope is PDF/DOCX files under `data/organized/questions`, their
matching `solutions`, and optional `rubrics`. Rubric/marking-guide filenames in
the solutions tree are recognized too. Matching uses filename/course metadata;
ambiguous pairs are proposed by Qwen and checked against the documents. Missing
or unresolved references become reported failures. For a precise scope, pass
`--papers-file data/my-papers.json`, a private array such as:

```json
[{"questions":"data/organized/questions/Invented/paper.pdf",
  "solutions":"data/organized/solutions/Invented/answers.pdf",
  "rubrics":"data/organized/rubrics/Invented/rubric.pdf"}]
```

Omit `rubrics` when none exists. Explicit selection never scans other dataset
files. Preparation retains literal text and ordered images, transcribing scans
with Qwen. Vision adapters receive images; other adapters receive text. A rejected
visual request can fall back to literal text with an explicit omitted-visual flag.
Image-dependent questions stay in the full-paper score maximum for every model.

If a whole-paper request exceeds context or its answer is truncated, the pipeline
maps question IDs to source pages and retries smaller batches (one question unit
per call). Each batch retains shared instruction/formula pages and source pages
for dependencies. It includes no reference answers or grading guide. Results use
`question-batched-baseline-v1`, retain the original attempt and all batch settings,
and merge answers by stable question ID. A visual unit that still exceeds context
can fall back to literal text, with omitted visuals reported. A unit that still
cannot fit is an explicit failure. No pages or questions are silently truncated.
Compare batched and one-call profiles separately; total usage includes recovery.
**Update (9 Dec 2026):** an evidenced truncated stream is also an eligible
trigger for question batching, besides context and output failures.

`--remote-tokenizer` first uses the deployment's `/v1/tokenize` count and context
limit for each exact request, including images. It needs no downloaded tokenizer
or limits JSON. Some provider routers expose only chat: a recognized unsupported
tokenizer route falls back to a **provider-enforced budget**, requesting the
published ceiling and letting the deployment validate the complete request.
Provider-reported smaller context/output ceilings are retried and recorded.
This fallback is explicitly labelled, never presented as verified exact preflight;
input counts come from provider usage/validation when available. Unknown published
ceilings remain blocked. Add `--strict-preflight` to require exact tokenization.
Alternatively omit it and supply `--limits-file data/deployment_limits.all.json`
for the existing verified local tokenizer/processor workflow. Unknown limits
remain blocked. Outputs request the largest verified allowance; provider-reported
lower ceilings and unsupported settings are handled with recorded bounded retries.
No overall call/token cap is imposed. One client shares concurrency 3 and 10
request starts/minute across preprocessing, tokenization, solving and judging.

Credentials come from `SWISSAI_RESEARCH_API_KEY` or a gitignored local `.env`;
the pipeline reads a literal assignment without executing the file. Use approved
endpoints/materials. Papers, references, credentials, model responses and reports
stay local and gitignored. Coding assistants must not inspect real data.

Outputs are in `results/pipelines/<run-id>/`: `report.md`, `scores.csv`, stage
status, frozen guides, normalized answers, criterion grades and per-paper toolkit
CSV/XLSX. Raw requests/responses, attempts, exact budgets and final settings remain
in the linked `results/pipe-*` runs. Failed jobs have blank scores, rather than
fabricated zeros. Genuine unanswered questions receive zero against the full
maximum. Truncated answers remain marked incomplete. Check both score and coverage.

`report.html` is an offline interactive comparison: sortable leaderboard, score
bars, score-versus-request-latency scatter, course/paper/rubric filters, CSV
download, and expandable effective settings/fallbacks. It fetches no remote
resources. Completion tokens per request second include prefill/transfer;
time-to-first-token and pure decoding speed are not measured by our nonstreaming
runner. For batch recovery, request time and usage sum the whole-paper attempt and
the batch calls. API failures remain visible in the same report.

A paper is `partial` when at least one solver is not `success` or at least one
answer is not `graded`. Expand the affected model with **Inspect** in `report.html`
for its statuses, fallback and error category. `scores.csv` contains those same
operational fields. `status.json` distinguishes paper-level preprocessing errors;
`progress.log` shows request/retry timing and provider error categories. Some
grading/schema failures currently retain only the generic `PipelineError` class,
so the exact validation reason cannot always be reconstructed from the report.
Reports update after each paper's grading stage; they are not per-model live views.

To include [Artificial Analysis](https://artificialanalysis.ai/) reference metrics,
set `ARTIFICIAL_ANALYSYS_KEY` (the configured local name) or
`ARTIFICIAL_ANALYSIS_API_KEY` in the ignored `.env` or environment. Only the
[documented free metadata API](https://artificialanalysis.ai/api-reference) is used:
one cached GET per run, no Pro endpoints, no exam/result uploads. The source/date
and model IDs are saved in `artificial_analysis.json`. Reference model-family
reasoning variants are listed individually, with ranges rather than assuming a
provider-default preset equals an AA-tested preset. AA index, hosting speed and
prices stay separate from our exam grades and Swiss AI timings. Unmatched models
and reference API failures are labelled; local benchmark reporting still works.

Run the synthetic toolkit example through the same live pipeline:

```bash
.venv/bin/python scripts/test_sample.py --run-id sample-001 --models all
# Test rubric generation as well:
.venv/bin/python scripts/test_sample.py --run-id sample-generated-001 --models qwen3.8-27b --without-provided-rubric
```

This helper creates a clean question-only derivative from the toolkit's public
synthetic source, uses its synthetic completed submission as the reference, and
selects only those files. `RawExams/Exam001.pdf` itself already contains answers.
Sample execution is a real API smoke test, not an automated unit test or an exam
accuracy benchmark. The unattended pipeline queries the gateway's `/v1/models`
before a new run. `--models all` selects available reviewed chat adapters and
freezes their exact IDs and safe deployment metadata in `config.json`. Resume
and grading recovery reuse that snapshot without refreshing the cohort. The
report lists excluded IDs and reasons; API listing alone does not prove inference
compatibility. Use `ai-scientist models --live` for a numbered current listing.
The registry also preserves retired profiles for historical comparisons.
Exit 0 means all requested jobs completed, 2 means
partial/failed outcomes were preserved, and 1 means setup/execution was blocked.

## Setup

Python 3.11+ on Linux/macOS. LibreOffice (`soffice` or `libreoffice`) is needed
only when a DOCX cannot be faithfully represented as simple Markdown.
Chrome or Chromium is needed for local answer-PDF rendering. No model weights,
GPU or remote PDF conversion service is needed. Model-based authoring/judging is
used by the unattended pipeline.
The current workspace already has a project-local `.venv`. For a fresh checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

Use `source .venv/bin/activate` before the commands below, or invoke
`.venv/bin/ai-scientist` directly. `python -m ai_scientist` is equivalent.

## Legacy interactive full cycle for one paper

From the project checkout:

```bash
bash scripts/run_paper.sh
```

The script asks before each stage; `n` or Enter stops and preserves completed
files. It uses the project `.venv` and the existing central CLI/runner. The
numbered menu accepts numbers/keys separated by spaces or commas. See the
[prompt-by-prompt entries and full model list](ONE_PAPER_WALKTHROUGH.md).
Missing limits can be created with your approval from public metadata.
Qwen3-8B, Qwen3.8-27B and Gemma 4 E4B have reviewed automatic setup; the latter
two accept images. Other profiles are recorded as unverified and stay blocked.
For a visual paper, use **model 2** and `data/deployment_limits.all.json` after
the setup below. Only the earlier Qwen3-8B synthetic pilot was live-tested.

1. Select an explicit question-only PDF/DOCX, solver model numbers/keys (or `all`), the
   limits file and local toolkit checkout.
2. Prepare locally and attest question-only content. Review flagged conversions.
3. Select one classifier model and approve its question-only API request. The
   LLM returns IDs/types from the fixed menu: single-choice MCQ, true/false,
   grouped MCQ/T-F subitems, multiple-select, matching, numeric, text, or other.
   Independently answered grouped subitems/matching pairs have separate IDs.
   Review the inventory against the paper; resolve flags and correct/add/remove
   units locally. Invalid or truncated classifier responses block progress.
4. Enter your numeric maximum, score policy and written rule **once per detected
   type**. Policies can be all-or-nothing, fixed increments, explicit allowed
   scores, or continuous partial credit. Use common type maxima or override
   per-unit maxima. Approve and freeze your human-authored marking specification.
5. Explicitly approve the whole-paper solver request. Its baseline prompt does
   not receive the classification, rubric, keys or marks. A key already in
   `SWISSAI_RESEARCH_API_KEY` is reused; otherwise hidden terminal entry is used
   for that process only, never saved in the session or a file.
6. Export anonymous answer PDFs through the offline bridge.
7. Review each PDF locally, enter numeric criterion marks and explanations, then
   approve saving them. Invalid ranges and score increments are rejected. Saved
   submissions survive stopping during marking. This is human grading; type
   classification does not automatically judge correctness or numeric tolerance.
8. Compile toolkit CSV/XLSX, joined benchmark scores, coverage and provenance.

The script prints its private `results/wizard-....json` session path. Continue
later with that exact path:

```bash
bash scripts/run_paper.sh --session results/wizard-REPLACE_WITH_PRINTED_ID.json
```

Completed stages are preserved. Interrupted solver jobs explicitly confirm
resume; the existing runner requires matching inputs/configuration and preserves
its attempt budget. Classifier resume also requires the same classifier key and
settings. Completed marking submissions retain their marks and still require
local PDF review. Changed originals, approved maps, or frozen rubrics require a
fresh session. Partially written rubric/export/output snapshots are preserved
and may require a fresh session rather than being overwritten.

Question maps stay in `data/classifications/`; your type policies and marking
specification stay in `data/marking/<session-id>/`. Classifier responses are
separate runs ending `-types` and are excluded from the wizard's answer-scoring
batch. The classifier receives only approved questions and fixed type names:
**this legacy workflow sends no rubric, rules or answer keys to a model**. Types can be
wrong or incomplete, so your inventory approval is required. Source files are
not read automatically before the preparation stage is approved.

## Prepare, review, approve, run

Only explicitly selected `.pdf` and `.docx` files inside
`data/organized/questions/` are accepted. Nothing recursively submits a folder.
Replace the example path with a question paper you have reviewed locally:

```bash
QUESTION_PAPER='data/organized/questions/Example Course/paper.pdf'
ai-scientist prepare --input "$QUESTION_PAPER"
```

Preparation is entirely local. It prints the prepared directory under
`data/prepared/<source-sha256>/` and conversion-check status, without question
text. Verify locally that:

1. The original contains questions only, without answers, rubrics, or annotations
   that reveal solutions.
2. Any flagged conversion preserves questions, instructions, equations, figures,
   numbering, and order. Passing mechanical checks clear routine conversions
   automatically; they do not prove semantic fidelity of every formula/diagram.

If both checks pass, explicitly record your approval:

```bash
ai-scientist approve --input "$QUESTION_PAPER"
# Only after reviewing a flagged conversion:
ai-scientist approve --input "$QUESTION_PAPER" --reviewed-conversion
```

`approve` always attests question-only status. Conversion fidelity is accepted
from passing local checks or an explicit review of flagged content. Editing
the source or any prepared artifact invalidates its approval. Keep the original
intact; prepare a changed source as a new input. Tampered caches fail closed.

List the pinned model keys:

```bash
ai-scientist models
```

Only `run` sends inference requests. It reads the key from the environment
variable `SWISSAI_RESEARCH_API_KEY`; it never opens `.env` automatically.
If you keep the key in a local gitignored `.env`, load it yourself:

```bash
set -a
source .env
set +a
```

Then run all selected models, or individual model keys, through the same CLI:

```bash
ai-scientist run --input "$QUESTION_PAPER" --models all --run-id baseline-001 --limits-file data/deployment_limits.all.json
ai-scientist run --input "$QUESTION_PAPER" --models qwen3.8-27b gemma4-e4b --run-id pilot-001 --limits-file data/deployment_limits.all.json
```

Multiple files can follow `--input`; repeated `--input` groups are accepted.
The entire selected batch must be prepared and approved before any request is
sent. The console shows operational status and result counts, never answers.

Before real inference, provide verified deployment context/output limits and
matching local tokenizer/processor assets. Create entries for all reviewed adapters with:

```bash
ai-scientist setup --models all --output data/deployment_limits.all.json
```

This is public metadata/tokenizer setup only: no API key, model weights, paper
content or inference. It verifies the gateway's exact vLLM flags, pins the
upstream tokenizer revision and generation config, checks a synthetic chat
template locally, and writes the selected limits JSON plus companion evidence.
The output ceiling follows remaining context and any generation cap. Existing
files are preserved; unreviewed overrides/deployment changes block setup.
Qwen3-8B is text-only. Qwen3.8-27B (model 2) and Gemma 4 E4B (model 3) also
check local image counting using a generated blank image. Image processors need
the optional `vision` dependencies. For a CPU-only project environment:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -e '.[vision]'
```

No weights are installed. All-model setup currently enables these three profiles
and leaves 21 explicitly unverified because their deployments do not publish
enough launch settings/output limits/revision information. It never copies an
upstream context size into a supposedly verified deployment cap. Existing limits
files are preserved; choose the new `.all.json` path in the wizard. Start a fresh
wizard session to change the model/limits used by an earlier failed classifier.

For other deployments, start from
`config/deployment_limits.example.json`; it is deliberately disabled and has
an unknown output cap, so copying it unchanged does not enable calls. Do not
replace an unknown cap with an example budget or the upstream context length.
Tokenizer/processor assets must already exist locally; runtime downloads and
remote tokenizer code are disabled. No model weights are loaded. Image counts
also require a verified matching preprocessing setup. The chosen input count,
largest permitted output budget, sources and asset hashes are recorded in run
configuration. Unverified limits, missing assets, and oversized inputs record
blocked jobs without requests. This setup remains necessary before a live pilot;
published model cards alone do not verify the gateway's deployment settings.

## Conversion and model behavior

- Simple PDF/DOCX content becomes Markdown. PDF pages retain explicit boundaries;
  simple DOCX headings and paragraph order are retained.
- Graphics, annotations, forms, suspicious glyphs, mixed PDF text sizes, Word
  math, tables, numbering, fields, and other unsupported structures route to
  visual preparation. These conservative checks cannot prove text fidelity.
- Visual PDFs render every page to PNG at 200 DPI. Visual DOCX files first
  become a local PDF using an isolated LibreOffice profile, then page images.
- No external conversion/OCR service is used. Missing conversion tools or
  oversized pages fail rather than silently losing content or downsampling.
- Vision models receive ordered page images. Text-only or vision-unverified
  models record `unsupported_input` for visual papers without making a request.
  Raw PDF attachments are not assumed to work on this API.
- The registry contains reviewed chat adapters, including research deployment
  variants added from the 2026-10-31 catalogue. New unattended runs query that
  catalogue and freeze the selected cohort. Unresolved identities, non-chat
  services and known provider copies stay excluded with a reason. Research
  variants retain their exact deployment names; they are not silently treated
  as replacements for older Apertus releases. The approved `run --models all`
  command uses the same discovery policy and pins its snapshot in its run config.
- Each model module records its exact provider-prefixed ID, public references,
  declared capabilities and sampling settings. The runner assigns output
  budgets after exact local chat-template counting. Where native
  settings are unverified, unspecified values remain provider defaults, explicitly
  noted in the profile. A client budget is not a claim about a server's limit.
- Report visual coverage separately and compare scores on common supported
  inputs; a skipped visual paper is not evidence of poor reasoning.

Qwen3-8B's preset, text transport and complete shell workflow passed a separately
authorized live synthetic smoke test on 2026-10-18. Other profiles still need
their own endpoint tests. A CSV `success` means a complete API answer was
received, not that the answer is correct.

## Scheduling, recovery, and outputs

Defaults: three concurrent requests, ten request starts per minute across all
models in the run, and at most three attempts per job. `--concurrency`,
`--requests-per-minute` (maximum 15), and `--max-attempts` (maximum 3) can lower
or adjust these explicit run settings. Other processes share the provider's
account quota; this limiter coordinates the current runner only.

Transient transport/HTTP failures retry with backoff and respect `Retry-After`.
Permanent failures are recorded without stopping other jobs. Received response
bodies are preserved before a retry wait. Requests never follow redirects or
fall back to a different model/provider. Do not run multiple owners of one run:
an OS file lock enforces this.

```text
results/<run-id>/
├── config.json                 # Frozen inputs, model presets, prompt, code hashes
├── responses.csv               # One row per paper/model/strategy job
├── journal.jsonl               # Durable attempt-start/result events
├── jobs/<job-id>.json           # Authoritative final job records
└── attempts/<job-id>/
    ├── 1.response.json         # Exact response bytes, even for non-JSON errors
    └── 1.metadata.json         # HTTP/transport metadata, timing, attempt number
```

CSV preserves multiline answer Markdown, identifiers, input mode, strategy,
status, timing, reported usage, finish reason, attempts, and error category.
Missing token usage remains unknown. Truncated/refused/empty answers are
`incomplete`; unsupported input is separate from `error`. Exit codes: `0` for
a finished run with no errors/incomplete answers, `1` for an operation blocked
or failed, `2` for recorded errors/incomplete answers or a wholly unsupported
batch, and `130` for interruption.

Resume explicitly with the same input selection, models, settings, and code:

```bash
ai-scientist run --input "$QUESTION_PAPER" --models all --run-id baseline-001 --limits-file data/deployment_limits.all.json --resume
```

Resume checks the frozen configuration, repairs an incomplete final journal
line, regenerates CSV from job records, and skips every recorded terminal job
(including errors, incomplete answers, and unsupported inputs). Use a new run
ID to deliberately retry terminal results. Interrupted jobs retain their attempt
budget; a lost connection cannot establish whether the server completed work,
so exactly-once remote execution cannot be guaranteed.

All data, prepared artifacts, credentials, inventories, and results stay
gitignored. Never send solutions/rubrics to any model or paste them into
assistants. Read [AGENTS.md](../AGENTS.md) before agent-assisted work.

## Offline scoring bridge

Every operation below is local. The toolkit checkout stays separate, on
`openai-compatible-endpoints`; its source is not copied or modified. The bridge
never invokes `score_exams.py`, reads `.env`, or calls a grading model.

Export one or more recorded runs into a fresh snapshot:

```bash
ai-scientist scoring export --run-id baseline-001 pilot-001 --batch-id comparison-001
```

```text
results/scoring/comparison-001/
├── batch.json                         # Frozen run selection and configuration hashes
├── Runs/<run-id>.config.json          # Original solver settings
└── <document-sha256>/                 # One workspace per question paper
    ├── submission_map.json            # Private model/strategy/run/job linkage and exclusions
    ├── Answers/Exam000001.md          # Exact original Markdown
    ├── Records/Exam000001.json        # Original job snapshot
    └── RawExams/Exam000001.pdf        # Anonymous formatted submission
```

Nonempty complete and incomplete answers are exported. Failed, empty, and
unsupported jobs stay in the mapping's exclusions; they are not invented zero
scores. PDFs render Markdown, tables, code and supported LaTeX math through
local MathML/Chrome. Remote images/resources are never fetched. Unsupported
math, images, text-coverage issues and detected overflow flag conversion for
local review. No model identity is added to PDFs or marking templates; an
answer can still identify itself in its own text, which is preserved unchanged.
Mechanical checks are conservative signals, not proof of semantic equivalence.

Once **you** author the marking specification, supply a private toolkit
`exam_config.json` and `rubric_manifest.json` as described in its
`docs/ADAPT_AN_EXAM.md` and `docs/FORMATS.md`. Keep
`approved_for_scoring=false`. Offline compilation needs the config and manifest;
its configured rubric PDF and prompt paths can remain absent. No rubric is
created by this manual bridge or inferred from solutions. The compiler's ordinary
filename pattern must accept `Exam000001` (or an equivalent configured pattern).

```bash
WORKSPACE='results/scoring/comparison-001/<document-sha256>'
MARKING_CONFIG='data/marking/<paper>/exam_config.json'
TOOLKIT='../command_line_scoring'

ai-scientist scoring template --workspace "$WORKSPACE" --config "$MARKING_CONFIG" \
  --toolkit "$TOOLKIT" --output results/human_marks.csv
```

Fill the blank `awarded_points` and `explanation` cells locally. Retain column
names/order and generated IDs/names/maxima. Exam-level human-review flag/reason
must agree across that submission's rows. The template's metadata sidecar pins
the submission snapshot, marking config/manifest and toolkit code version.
Missing marks are never interpreted as zero. To compile an interim subset,
remove **all** rows of an entirely unmarked submission; a marked submission
must include every criterion. Use `--require-complete` for an exact full batch.

```bash
ai-scientist scoring compile --workspace "$WORKSPACE" --config "$MARKING_CONFIG" \
  --toolkit "$TOOLKIT" --marks results/human_marks.csv \
  --output-dir results/marking-001 --require-complete
# Add --reviewed-conversions only after inspecting all flagged answer PDFs.
```

Compilation validates criterion identity, maxima, numeric ranges/grids and
review flags through the toolkit, then publishes a fresh directory containing:

- Unchanged toolkit `ai_grades.csv`, `ai_grades.xlsx`, and human-review exports.
- `benchmark_scores.csv`: criterion marks joined to paper/model/strategy/run/job
  identity and solver status, with `marking_source=human`.
- `coverage.csv`: graded versus ungraded exported submissions. Consult the
  submission mapping separately for failed/empty/unsupported exclusions.
- `evals/*.json`, the exact input marking CSV, and `provenance.json`.

Exports refuse overwrites and reject changed submission artifacts/settings or
marking specifications. Choose new batch/template/output names after changes.
The original solver `responses.csv` remains unchanged. This manual bridge does
not perform automatic marking; the separate unattended `pipeline` does.

## Code and tests

`runner.py` owns execution. `documents.py` owns preparation/approval, and
`results.py` owns persistence. `models/<model>.py` exports `MODEL` plus
`build_request(prepared_paper, prompt)`; add its module to the explicit registry.
Model modules contain no HTTP calls, execution loops, CLI parsing, or CSV code.

The baseline strategy supplies `NAME`, `PROMPT`, and
`build_request(model, prepared_paper)`. The Python runner accepts a strategy
through this contract, recording it in configuration and CSV. More involved
harness orchestration can extend the shared runner while retaining adapters,
prepared inputs, and result contracts. The unattended `pipeline` adds automatic
grading and question-batch recovery. **Update (9 Dec 2026):** retrieval and
solver tools now exist in the separate harness (`src/ai_scientist_harness/`;
see the README). The legacy offline scoring bridge lives in
`scoring.py`; local answer rendering lives in `submission_pdf.py`, and
`budgets.py` owns context/output preflight.

```bash
python -m unittest discover -s tests -v
```

Tests generate their own temporary repositories and synthetic papers. HTTP
responses and time are mocked at system boundaries; no real dataset files,
credentials, or live inference endpoints are used. The DOCX visual integration
test uses local LibreOffice and skips when that executable is unavailable.
