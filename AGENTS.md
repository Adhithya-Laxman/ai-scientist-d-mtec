# AI Scientist: D-MTEC

## Explicit user instruction: no dataset reading or analysis

**DO NOT READ OR ANALYZE THE QUESTIONS, DATA, OR SOLUTIONS.**

During the current planning and implementation work, assistants must not open,
inspect, parse, extract, render, summarize, or analyze any real dataset contents.
This includes question papers, lecture/context materials, solutions, rubrics,
derived Markdown/text, model outputs, and data manifests. Do not search inside
`data/` or run a converter, model request, or evaluation on real documents.
This restriction applies to the main assistant, sub-agents, and tool outputs.

Work only on code, project instructions, public technical documentation, and
synthetic fixtures. The earlier permission to read `structure_of_raw_data.txt`
covered that inventory alone; it grants no access to the documents it lists.
Writing a pipeline does not authorize executing it on real data. Any later
local processing run requires the user's explicit instruction for that operation
and must keep document contents out of assistant context and tool output.

## Project and current scope

ETH Data Science Lab F2026, Project 22: evaluate open-weight models on D-MTEC
problems and measure the incremental benefit of an agent harness. Exercises,
mock papers, and past exams are currently eligible source material. Establish
a reproducible plain-prompt baseline before changing the solving configuration.
Confirm final evaluation targets and permitted resources with the supervisor.

## Data boundary: applies to coding assistants too

The user has explicitly forbidden assistants from reading dataset contents.
Being outside the set of evaluated models does not exempt a coding assistant.
Work on code and synthetic fixtures. Read a dataset inventory only when the
user explicitly authorizes that specific file; permission for an inventory
does not authorize opening the documents it lists.

- Keep original and organized documents, solutions, rubrics, extracted text,
  embeddings, manifests, and model results local and gitignored. A private
  GitHub repository is not permission to commit them.
- Never expose dataset contents through assistant context, tool output, chats,
  issues, PRs, or general cloud storage. Document viewing and extraction stay
  local to the human or an explicitly authorized processing pipeline; assistants
  must not view the originals or extracted contents. Avoid broad searches and
  commands that implicitly include `data/`.
- Treat filesystem names and inventories as metadata that can identify people
  or reveal benchmark details. Keep real inventories and manifests ignored;
  use invented names and documents in tracked examples and tests.
- Do not run an organizer, parser, scorer, indexer, or model job on real data
  without an explicit request to execute that operation. Local scripts may
  process documents for the user, but their contents must not enter tool output.
- Rubrics are authored exclusively by the human. Keep rubric contents, criterion
  manifests, answer keys, and marking rules out of every model, including open
  models, grading models, and coding assistants. Use synthetic criteria in tests.
  The scoring bridge supports human-entered marks and local deterministic
  validation/compilation. Never invoke the toolkit's networked `score_exams.py`.
- Model/API execution requires a separate instruction. Use only approved
  endpoints for the specified data class; supplied links alone do not authorize
  a data upload. Verify the provider's data policy for confidential material.

## Local organization

`scripts/organize_data.py` previews filename-based classification. Run commands
from the repository root; defaults are `data/` to `data/organized/`:

```bash
python3 scripts/organize_data.py
python3 scripts/organize_data.py --apply
```

These commands are instructions for the human, not standing permission for
an assistant to run them. `--source` and `--output` select other paths inside
`data/`. Output must be new and gitignored. Copying preserves the source.

- `context/`: candidate lecture slides, readings, summaries, and references.
- `questions/`: candidate question-only exams, exercises, and mock papers.
- `solutions/`: answer/rubric documents, including papers with both questions
  and answers. Keep the whole mixed document here until it is split locally
  and the extracted questions are checked by a human.
- `needs_review/`: ambiguous, annotated, or potentially student-authored files;
  archives, supporting datasets, code, and media also stay here for review.
- `manifest.json`: local provenance and classification reasons. Every entry
  initially has `review_status: required`. `COPY_COMPLETE` is written only
  after every planned file was copied; a manifest alone does not prove success.

Filename classification does not certify question-only or answer-free content.
A human must review candidates locally before releasing them to a solver or
retrieval index. Lecture slides and summaries can contain worked answers.
The organizer does not extract text, split mixed PDFs, pair questions with
solutions, unpack archives, deduplicate documents, or validate official rubrics.
An interrupted copy may leave partial output; preserve originals and choose a
new output after local inspection. Do not delete or overwrite data automatically.

## Evaluation and leakage controls

- Keep solver inputs separate from grading references. Solver jobs should
  access only approved questions and approved context, never the whole data
  directory, `solutions/`, `needs_review/`, or grading artifacts.
- Record plain questions and questions with lecture context as different
  configurations. Full supplied context and retrieved context are also distinct.
  Context is permissible only under the agreed experiment protocol; it is
  not automatically authorized for every exam or endpoint.
- Review permitted context against target questions. Keep evaluation answers,
  rubrics, answer-bearing annotations, and duplicate worked solutions outside
  solver context and retrieval. Record any intentionally answer-bearing study
  material as a separate, explicitly agreed experimental condition.
- Separate development and final evaluation by exam/problem family; keep
  duplicates and close variants together. Tune on development data and freeze
  the configuration before final evaluation. Holding out public papers does
  not prove absence from a model's pretraining data.
- Preserve original question information, necessary figures, and shared context.
  Track model/version, prompt/configuration, allowed tools/context, token and
  reasoning budgets, timestamps, outputs, failures, and truncation locally.
- Score verified rubric points, report the sample size and coverage, and check
  automated grading against human judgments. Distinguish official solutions
  from community solutions and student submissions. Report runtime/token cost
  alongside score improvements; a strong baseline is a valid finding.

## Credentials and repository changes

Keep keys in gitignored `.env` files or local environment variables. Never
display their contents, commit them, or include them in logs. If a key leaks,
stop using it and tell the owner; revocation may be limited for Swiss AI keys.
Use placeholders in examples. Check ignored status and staged paths before
any explicitly authorized commit. Stage exact code/doc paths; never `git add .`
or force-add ignored paths. Keep the repository private under the user's account.
Commit, push, collaborator/access changes, and repository visibility changes
require the user's instruction.

## Development and verification

Use Python's standard library for the organizer. Tests must create their own
temporary synthetic data and must never read `data/`. Run the synthetic checks:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Use TDD at the agreed public seams: model `build_request`, local
prepare/approve/load, the shared runner's durable outputs, and CLI behavior.
Work in vertical slices: one failing behavioral test, the implementation that
passes it, then the next slice. Mock external HTTP and time, not internal
collaborators. Preserve the explicit ban on real-data and live-inference tests.

The baseline package's dependencies are declared in `pyproject.toml`. The CLI
is `ai-scientist` (or `python -m ai_scientist`) in the project environment.
Only `runner.py` owns execution; model modules supply settings and payloads.
`prepare` and `approve` are local human workflows, not permission for an
assistant to inspect data. `run` requires human-approved artifacts and an
environment key. Never run these three commands on project data during coding.
CLI help and the code-only `models` listing are safe inspection commands.

Scoring commands are also human workflows. Assistants may execute them only on
temporary synthetic fixtures during implementation. Exported batches freeze
submission contents and identity mappings; changed inputs require a new batch.
Whole-paper baseline requests remain independent; question-wise solving and
human-authored deterministic marking rules are deferred. See
`docs/SYSTEM_DESIGN.md` for the agreed integration and data contracts.

Report synthetic checks separately from real-data execution. Consult the
supervisor's exam-scoring toolkit and `docs/ADAPT_AN_EXAM.md` when implementing
scoring compatibility; do not infer its schema or run its demo on real data.
For library/framework/SDK/API/CLI/cloud-service documentation questions, use
Context7: resolve the library ID first, then query the relevant documentation.
This is unnecessary for standard-library scripts and general business logic.
