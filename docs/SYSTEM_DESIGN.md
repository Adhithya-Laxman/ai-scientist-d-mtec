# Solver and human-marking integration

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
