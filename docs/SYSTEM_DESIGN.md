# Solver and human-marking integration

```mermaid
flowchart TD
    Q[Question PDF / DOCX] --> P[Local preparation and question-only approval]
    P --> B[Context and output budget preflight]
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
invented papers, answers, and criteria. No real-data or live-inference tests.
