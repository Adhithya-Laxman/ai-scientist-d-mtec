# AI Scientist: D-MTEC

Whole-paper, questions-only baselines for ETH Data Science Lab Project 22.
One runner executes every model; separate model modules provide settings and
request formats. An offline bridge exports anonymous submissions, accepts
human-entered criterion marks, and reuses the supervisor's local compiler.
Rubrics are human-authored and never sent to any model.

See [the system diagram](docs/SYSTEM_DESIGN.md) and
[published model limits](docs/MODEL_LIMITS.md).

## Setup

Python 3.11+ on Linux/macOS. LibreOffice (`soffice` or `libreoffice`) is needed
only when a DOCX cannot be faithfully represented as simple Markdown.
Chrome or Chromium is needed for local answer-PDF rendering. No model weights,
GPU, remote PDF conversion service, or model-based grader are needed.
The current workspace already has a project-local `.venv`. For a fresh checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

Use `source .venv/bin/activate` before the commands below, or invoke
`.venv/bin/ai-scientist` directly. `python -m ai_scientist` is equivalent.

## Interactive full cycle for one paper

From the project checkout:

```bash
bash scripts/run_paper.sh
```

The script asks before each stage; `n` or Enter stops and preserves completed
files. It uses the project `.venv` and the existing central CLI/runner. The
numbered menu accepts numbers/keys separated by spaces or commas. See the
[prompt-by-prompt entries and full model list](docs/ONE_PAPER_WALKTHROUGH.md).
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
**no model ever receives your rubric, rules or answer keys**. Types can be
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
matching local tokenizer/processor assets. Create all 24 entries with:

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
- The registry freezes 24 chat candidates from the public catalogue checked on
  2026-10-17. It excludes non-chat models, temporary deployments, unresolved
  aliases, and verified duplicate provider copies. Thinking variants remain
  distinct configurations. No run discovers or substitutes models dynamically.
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
assistants. Read [AGENTS.md](AGENTS.md) before agent-assisted work.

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
created by this project or inferred from solutions. The compiler's ordinary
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
The original solver `responses.csv` remains unchanged. Question-wise prompting,
model grading, and human-authored deterministic marking are not implemented.

## Code and tests

`runner.py` owns execution. `documents.py` owns preparation/approval, and
`results.py` owns persistence. `models/<model>.py` exports `MODEL` plus
`build_request(prepared_paper, prompt)`; add its module to the explicit registry.
Model modules contain no HTTP calls, execution loops, CLI parsing, or CSV code.

The baseline strategy supplies `NAME`, `PROMPT`, and
`build_request(model, prepared_paper)`. The Python runner accepts a strategy
through this contract, recording it in configuration and CSV. More involved
harness orchestration can extend the shared runner while retaining adapters,
prepared inputs, and result contracts; retrieval, solver tools, question-wise
execution and model grading are not in v1. The offline scoring bridge lives in
`scoring.py`; local answer rendering lives in `submission_pdf.py`, and
`budgets.py` owns context/output preflight.

```bash
python -m unittest discover -s tests -v
```

Tests generate their own temporary repositories and synthetic papers. HTTP
responses and time are mocked at system boundaries; no real dataset files,
credentials, or live inference endpoints are used. The DOCX visual integration
test uses local LibreOffice and skips when that executable is unavailable.
