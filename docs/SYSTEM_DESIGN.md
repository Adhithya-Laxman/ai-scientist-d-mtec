# Unattended benchmark pipeline

```mermaid
flowchart TD
    Q[Questions] --> P[Local text and ordered page images]
    S[Reference solutions] --> P
    R[Optional supplied rubric] --> P
    P --> OCR[Qwen literal transcription for scans]
    OCR --> G[Qwen reference matching and frozen grading guide]
    G --> F[Finish preprocessing all selected papers]
    F --> B[Whole-paper baseline: question source and IDs only]
    API[GET /v1/models] --> A[Available reviewed chat adapters]
    A --> SNAP[Freeze exact IDs and safe metadata per run]
    SNAP --> B
    B --> C[One client and shared rate limiter]
    C --> T[Exact deployed tokenization and context preflight]
    T --> M[Solvers: images or literal text]
    M --> O[Original responses and final execution state]
    M --> LIMIT{Input limit or truncated answer?}
    LIMIT --> QB[Question-only page map and smaller batches]
    QB --> C
    O --> N[Strict answer parsing or extract-only normalization]
    N --> L[Local objective answer checks]
    N --> J[Qwen semantic judging]
    G --> L
    G --> J
    L --> V[Offline toolkit validation and compilation]
    J --> V
    V --> REPORT[Scores, coverage, fallbacks and exact successful settings]
    REPORT --> H[Optional human review after completion]
```

The CLI provides `pipeline preprocess`, `baseline`, `grade`, and `all`. These
stages have no human gates. `all` completes each stage across the selected papers
before starting the next stage. Each run freezes source/code/configuration hashes;
resume reuses matching checkpoints, requests and grades. A process lock prevents
two writers. Errors are per paper/model and do not stop unrelated jobs.
`grade --from-run <parent> --run-id <new>` preserves the parent's verified frozen
guide and solver records, reuses completed grades and retries failed grades in a
new provenance chain. Matching inputs/settings are required; the parent's config
hash and the recovery code are recorded. No solver request or rubric authoring is
repeated, and original artifacts remain intact.

`preparation.py` scopes sources by role and retains all pages, literal text and
images. `pipeline.py` orchestrates matching, transcription, frozen artifacts,
question-only solver packets, anonymous judging and recovery. `autograding.py`
validates guide structure and objective checks. `runner.py` alone owns network
execution, limits, request adaptation and raw attempts. Adapters still only build
payloads; future harness strategies reuse these same components.

Supplied rubrics are normalized with their scoring policies preserved and labelled
`RUBRICS PROVIDED`. Otherwise Qwen assigns difficulty-based maxima and explicit
grading rules from the questions and reference solutions, labelled `LLM GENERATED`.
Criteria retain question IDs and role/page evidence. The toolkit validates the
projected manifest, every finite score, allowed score grids and dependencies.
Semantic correctness of an authored guide or judge decision remains an empirical
limitation; automatic validation is never described as human approval.

Each solver receives only its question source and the output schema/question IDs.
It cannot access the reference documents or frozen guide. Local checks cover
choice, boolean, set, matching and numeric tolerance/unit policies. Other criteria
go to the designated judge with anonymous worked answers and frozen references.
The judge may recommend post-run review without blocking completion. The toolkit's
network/Responses grader remains unused; its offline validator/compiler are reused.

The optional remote-tokenizer path obtains the exact deployed chat count and
context limit through `/v1/tokenize`; the local verified-tokenizer path remains.
One client/scheduler serves all roles. Attempts and recognized provider-specific
fallbacks preserve original requests/responses and final settings. `batching.py`
recovers context overflow or truncated whole-paper outputs using question units,
their relevant source pages and shared instructions. Page maps use questions only,
never grading references. Independent batch answers merge by question ID; derived
records link to hash-checked original and batch artifacts. They retain the distinct
`question-batched-baseline-v1` strategy, all effective settings and summed usage/
request time. A mapping failure preserves other models' whole-paper results.
Image rejection
can route to complete literal text, with omitted visuals recorded. Never shrink
the full-paper denominator. Exhausted output allowances remain incomplete; failed
inference or grading jobs remain ungraded, with no invented mark.

`results/pipelines/<run-id>/report.md` and `scores.csv` join grades to model/job
identities, final mode, output allowance, settings and adaptation history. Raw
request, response and budget artifacts remain in the linked `results/pipe-*` runs.
Per-paper `criteria.csv` attributes each score to `local_rule` or `llm_judge`.
All data, credentials and generated outputs are gitignored. Tests use invented
documents and mocked HTTP; live synthetic smoke tests require explicit authorization.

`report.html` provides offline filters, a sortable leaderboard, quality/latency
charts and expandable final settings. `external_reference.py` optionally joins
a single cached Artificial Analysis free-API metadata snapshot by exact normalized
model-family names. It preserves all published reasoning variants and stable IDs;
it does not assume provider defaults match an evaluated preset. Its separate
reference table includes the AA index, hosting speed, first-token latency and
public pricing where available. Those external numbers never enter grading or
our timing calculations. The frontend has no external scripts or network access;
API credentials and the full catalogue are excluded from the HTML.

## Legacy solver and human-marking integration

The following documents the preserved interactive wizard, rather than the
unattended `pipeline` commands above.

```mermaid
flowchart TD
    Q[Question PDF / DOCX] --> P[Local preparation and question-only approval]
    P --> B[Context and output budget preflight]
    P --> T[Question-only LLM type classification]
    T --> V[Human reviews IDs and types]
    V --> U[Human enters local policy per type]
    U --> RUB
    A[Model adapters and verified limits] --> B
    B --> R[Central runner: concurrency, retries, resume]
    R -->|Questions only| M[Swiss AI models]
    M --> O[Original responses, job records, answers CSV]
    O --> E[Fixed export batch: one workspace per paper]
    E --> PDF[Anonymous locally rendered answer PDFs]
    E --> MAP[Private submission-to-job mapping]
    PDF --> H[Human marking]
    RUB[Human-authored rubric: local only] --> H
    H --> C[Local toolkit validation and compilation]
    C --> G[Toolkit grade CSV and review exports]
    G --> J[Joined benchmark CSV]
    MAP --> J
```

The existing solver is separate from the supervisor's `command_line_scoring`
checkout. Our central CLI owns the bridge. The toolkit remains on
`openai-compatible-endpoints`, with its source unchanged. Only its offline
validation and compiler are reused; its model-based scorer is excluded.

Rubrics and criterion manifests are exclusively human-authored and never model
inputs. No assistant may inspect actual marking materials or dataset contents.
Future deterministic marking rules will be added by the human; v1 imports
human-entered criterion marks. No points are invented, inferred by a model, or
substituted for missing marks.

Whole-paper direct prompting is the initial baseline. Question-wise prompting
is a separate future configuration. Nonempty incomplete answers remain eligible
for partial-credit marking. Empty answers, transport failures, and unsupported
inputs remain explicit coverage outcomes, never fabricated zero scores.

The optional interactive shell workflow reuses this CLI and runner. A separate
`question-types` strategy sends only the approved paper and fixed type names;
it proposes unit identities/types, never points or grading rules. The human
approves or repairs that inventory, supplies policies per detected type and
freezes the resulting local specification before solver execution. Mapping a
human-approved type to a human-authored policy is local and deterministic.
Neither the type map nor the rubric is added to the whole-paper baseline.
The classifier's run and cost remain separate from the answer-scoring batch.

Export batches are new immutable snapshots of source job records, original
answer Markdown, rendered submissions, and identity mappings. PDF conversion
is local and cannot fetch remote assets. Passing mechanical checks clears a
conversion automatically; flagged conversions need explicit human review.
Conversion checks do not prove semantic equivalence of all equations/figures.

Model profiles distinguish upstream published capabilities from documented
deployment limits. Public sources and verification dates accompany limits.
Output budgets use the largest verified allowed allowance after input and
context reservations. Unknown capabilities block rather than silently guess,
truncate, or split a paper. Transient failures retain bounded retries; answers
that exhaust a valid output budget are preserved for marking.

The existing `responses.csv` remains a solver execution record. Toolkit grades
retain their established schema; a separate benchmark CSV joins criterion
scores to paper/model/strategy/run/job identities. All source data, private
maps, rubric files, marks, reports, and generated outputs remain gitignored.

Tests cross the existing public CLI and file-output seams with temporary,
invented papers, answers, and criteria; the automated suite uses mocked HTTP.
A separately authorized live synthetic Qwen3-8B shell test completed all eight
stages, including local dummy marking and CSV/XLSX compilation. It used a
question-only derivative of the toolkit's invented example. No real benchmark
papers or marking materials were inspected or sent.
