# AI Scientist: D-MTEC

Whole-paper, questions-only baselines for ETH Data Science Lab Project 22.
One runner executes every model; separate model modules provide settings and
request formats. Model answers are collected here, not graded.

## Setup

Python 3.11+ on Linux/macOS. LibreOffice (`soffice` or `libreoffice`) is needed
only when a DOCX cannot be faithfully represented as simple Markdown.
The current workspace already has a project-local `.venv`. For a fresh checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

Use `source .venv/bin/activate` before the commands below, or invoke
`.venv/bin/ai-scientist` directly. `python -m ai_scientist` is equivalent.

## Prepare, review, approve, run

Only explicitly selected `.pdf` and `.docx` files inside
`data/organized/questions/` are accepted. Nothing recursively submits a folder.
Replace the example path with a question paper you have reviewed locally:

```bash
QUESTION_PAPER='data/organized/questions/Example Course/paper.pdf'
ai-scientist prepare --input "$QUESTION_PAPER"
```

Preparation is entirely local. It prints the prepared directory under
`data/prepared/<source-sha256>/`, without question text. Open the original and
the prepared `input.md` or every `page_*.png` yourself, locally. Verify that:

1. The original contains questions only, without answers, rubrics, or annotations
   that reveal solutions.
2. The prepared input preserves all questions, instructions, equations, figures,
   numbering, and their order.

If both checks pass, explicitly record your approval:

```bash
ai-scientist approve --input "$QUESTION_PAPER"
```

`approve` is a human attestation, not an automated correctness check. Editing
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
ai-scientist run --input "$QUESTION_PAPER" --models all --run-id baseline-001
ai-scientist run --input "$QUESTION_PAPER" --models qwen3-8b gemma4-31b --run-id pilot-001
```

Multiple files can follow `--input`; repeated `--input` groups are accepted.
The entire selected batch must be prepared and approved before any request is
sent. The console shows operational status and result counts, never answers.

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
  declared capabilities, generation budget, and sampling settings. Where native
  settings are unverified, unspecified values remain provider defaults, explicitly
  noted in the profile. A client budget is not a claim about a server's limit.
- Report visual coverage separately and compare scores on common supported
  inputs; a skipped visual paper is not evidence of poor reasoning.

Generation presets and deployed parameter acceptance still require a separately
authorized service smoke test. A CSV `success` means a complete API answer was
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
or failed, `2` for recorded errors/incomplete answers, and `130` for interruption.

Resume explicitly with the same input selection, models, settings, and code:

```bash
ai-scientist run --input "$QUESTION_PAPER" --models all --run-id baseline-001 --resume
```

Resume checks the frozen configuration, repairs an incomplete final journal
line, regenerates CSV from job records, and skips every recorded terminal job
(including errors, incomplete answers, and unsupported inputs). Use a new run
ID to deliberately retry terminal results. Interrupted jobs retain their attempt
budget; a lost connection cannot establish whether the server completed work,
so exactly-once remote execution cannot be guaranteed.

All data, prepared artifacts, credentials, inventories, and results stay
gitignored. Never send solutions/rubrics to the solver or paste them into
assistants. Read [AGENTS.md](AGENTS.md) before agent-assisted work.

## Code and tests

`runner.py` owns execution. `documents.py` owns preparation/approval, and
`results.py` owns persistence. `models/<model>.py` exports `MODEL` plus
`build_request(prepared_paper, prompt)`; add its module to the explicit registry.
Model modules contain no HTTP calls, execution loops, CLI parsing, or CSV code.

The baseline strategy supplies `NAME`, `PROMPT`, and
`build_request(model, prepared_paper)`. The Python runner accepts a strategy
through this contract, recording it in configuration and CSV. More involved
harness orchestration can extend the shared runner while retaining adapters,
prepared inputs, and result contracts; retrieval/tools/scoring are not in v1.

```bash
python -m unittest discover -s tests -v
```

Tests generate their own temporary repositories and synthetic papers. HTTP
responses and time are mocked at system boundaries; no real dataset files,
credentials, or live inference endpoints are used. The DOCX visual integration
test uses local LibreOffice and skips when that executable is unavailable.
