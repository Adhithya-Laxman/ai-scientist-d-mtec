# AI Scientist: D-MTEC

## Payload storage: references only, never duplicate images or vectors

For every implementation, store each image and embedding payload once in a
private immutable content-addressed store. Persist question/document IDs plus
verified content hashes and reference IDs in logs, metadata, JSON, CSV and
serialized request bodies; never repeat base64 images, image bytes, embedding
arrays or source documents in those records. Preserve media type, dimensions,
encoder/model/input identity and exact hydration needed for execution/recovery.
Question ID alone does not identify a particular image or embedding version.
Test every writer path, including root arrays, escaped strings and exports;
request retries and model/tool variants must reuse the same stored object.

On storage audits, inspect hashes/counts only and actively reclaim verified
closed duplicates. Never prune a live/shared object store from a reference scan:
an object can be published before its referencing checkpoint commits. Keep
active writers, required vector indexes, raw audit evidence, successful caches,
request journals and pinned results intact. Use locks, byte-identical sharing
or lossless verified reference migration, with a private recovery journal.
Document retained exceptions precisely; do not claim reference-only coverage
when legacy/raw writers still bypass it. Never restart a run for storage work.

## Authorized runs: continuous progress and immediate recovery

### Runtime fixes belong in application source

When running the main script exposes an issue, implement the fix in the
maintained application source and cover it with a relevant synthetic regression
test. Future normal runs must receive the fix through the application itself.
Do not implement a runtime fix only in recovery files, diagnostic scripts,
launch wrappers, or frozen runtime copies. Recovery tooling may preserve saved
progress and deploy a tested source fix; it must not substitute for fixing the
application. Do not add recovery machinery to work around a source bug.
An explicit human stop suspends automatic recovery and resume until the human
authorizes starting again.

The human's highest operational priority is avoiding preventable idle time.
When an authorized run fails, actively diagnose and repair it in the same turn;
do not merely publish repeated blocked-status messages. Preserve completed
results, original identities, cached solver/tokenizer/grade outputs and every
spent allowance. Test the fix, then resume only the failed stage/batch through
the guarded launcher after verifying the exact old worker is dead. Never replay
a consumed/unknown launch or hot-edit a frozen active runtime. A changed runtime
requires a newly frozen compatible continuation with parent lineage.

Act on authorization already given; do not ask again. On 22 November 2026 the
human explicitly approved `deepseek-v4.1-flash-1017` for the hybrid coach and
practice panel. Preserve the original exam model IDs, judge, endpoint, three
credentials, shared 45 starts/minute and finite retry/step budgets. Escalate a
genuinely unresolved blocker once, clearly, while continuing independent work.
Keep the existing thirty-minute recovery monitor active through recoverable
failures; after paper stages begin report every check. Never claim zero downtime
or successful recovery without fresh process and checkpoint evidence.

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
- The unattended pipeline may send selected question papers, solutions and
  supplied rubrics to its designated open-model preprocessing/rubric author,
  and frozen grading references plus anonymous answers to its designated judge.
  Solving models receive questions and permitted experimental resources only.
  Coding assistants still work exclusively on source and synthetic fixtures.
  Existing rubrics retain `RUBRICS PROVIDED`; absent rubrics are generated by
  Qwen with difficulty-based marks and labelled `LLM GENERATED`. Freeze grading
  artifacts before solving and reuse them across all compared models.
- Unattended execution has no human approval, correction or marking prompts.
  Record automatic validation, failures and uncertainty honestly; human review
  happens only after completion. Never manufacture human-attestation artifacts.
  Preserve legacy manual workflows separately. Use toolkit validation and
  compilation with actual grading-source attribution; do not assume its
  Responses/PDF network grader is compatible with the chat-completions endpoint.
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
The legacy manual workflow requires local review before release. The unattended
pipeline uses automatic question-only/reference checks and records their limits;
it never manufactures a human attestation. Lecture slides and summaries can
contain worked answers.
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
  Unattended preparation retains both page images and literal text, using
  automatic transcription for scans. Vision models receive original images.
  On 26 November 2026 the human authorized C3 figure descriptions for text-only
  models: generate literal descriptions from question images only, using the
  designated vision-capable author, without solving or filling missing details.
  Cache by question text, image content, author and prompt; label descriptions
  as generated and potentially inaccurate, preserve original text, and record
  unavailable descriptions. Apply to future work without retrying old outcomes
  or changing an active frozen runtime. Image-dependent
  questions remain in the full-paper score denominator; record omitted visual
  information as an input limitation instead of removing those questions.
  Track model/version, prompt/configuration, allowed tools/context, token and
  reasoning budgets, timestamps, outputs, failures, and truncation locally.
- Score verified rubric points, report the sample size and coverage, and check
  automated grading against human judgments. Distinguish official solutions
  from community solutions and student submissions. Report runtime/token cost
  alongside score improvements; a strong baseline is a valid finding.

## Results formatting: awake-only elapsed time

When formatting baseline and harness benchmark results, remind the user to apply
awake-only elapsed times consistently across both. Exclude only suspend/hibernate
intervals confirmed by system records; label unavailable historical corrections
as unknown. Preserve raw timing artifacts, and distinguish awake elapsed time from
provider request latency. Implement this in the results/reporting layer after the
current run; this reminder does not authorize stopping, restarting or changing an
active benchmark. Keep the monitor's awake elapsed time separate from unchanged
raw benchmark timings until reporting is updated.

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
The unattended pipeline extends these seams with role-scoped preparation and
the `pipeline preprocess/baseline/grade/all` CLI stages and their durable files.
Work in vertical slices: one failing behavioral test, the implementation that
passes it, then the next slice. Mock external HTTP and time, not internal
collaborators. Preserve the explicit ban on real-data and live-inference tests.

The baseline package's dependencies are declared in `pyproject.toml`. The CLI
is `ai-scientist` (or `python -m ai_scientist`) in the project environment.
Only `runner.py` owns execution; model modules supply settings and payloads.
`prepare` and `approve` are local human workflows, not permission for an
assistant to inspect data. `run` requires human-approved artifacts and an
environment key. Never run these three commands on project data during coding.
The separate unattended path records automatic provenance instead of human
approval. Long preprocessing and any number of independent jobs are allowed;
retain global rate/concurrency limits and bounded retries per failed request.
Grading-only recovery uses a new run ID with `--from-run`: preserve the parent,
verify source/rule/solver hashes, reuse completed grades, and record the parent
config hash. Do not edit old run configs to bypass strict resume checks.
Use the largest verified output allowance; no arbitrary total-call/token cap.
CLI help and the code-only `models` listing are safe inspection commands.

Scoring commands are also human workflows. Assistants may execute them only on
temporary synthetic fixtures during implementation. Exported batches freeze
submission contents and identity mappings; changed inputs require a new batch.
Whole-paper baseline requests remain independent. The unattended pipeline uses
local objective rules and anonymous LLM judging under a frozen guide. The user
authorized automatic smaller question batches when whole-paper input/output hits
model limits. Map source pages from questions only; preserve shared instructions,
dependencies and figures. Record `question-batched-baseline-v1` separately from
one-call baselines, preserve all attempts and aggregate usage/timing. Never pass
reference answers or grading rules to a batch solver. If one unit still cannot fit,
record the limitation rather than truncating its source. See
`docs/SYSTEM_DESIGN.md` for the agreed integration and data contracts.

The user explicitly authorized a live full-cycle test of the toolkit's synthetic
example across the original 24 chat adapters and subsequently requested current
API catalogue discovery and missing evaluation entries on 2026-10-31. New
unattended runs freeze available reviewed chat IDs and safe deployment metadata;
resume and grading recovery retain that cohort. Record exclusions and unresolved
identities instead of guessing aliases or capabilities. `scripts/test_sample.py`
creates clean questions from its public generator source and explicitly scopes
only the synthetic references. This does not authorize any real-dataset execution
or inspection. Report unavailable models, rejected modes and final fallback states
honestly; exclude embedding, reranking and speech models. Read credentials only in
the local execution process and never emit them. Remote tokenization is an API
request and shares the same privacy boundary, rate limiter and attempt records.
Provider routers may reject `/tokenize` while supporting chat. The adaptive
pipeline records a `provider_enforced` fallback using the published output ceiling
and explicit server validation/usage; never label this as verified exact preflight.
Unknown published ceilings remain blocked. `--strict-preflight` disables this
fallback. Keep the final accepted budget, parameters and mode in the report.

Artificial Analysis integration is limited to its documented free model-metadata
GET endpoint. The user configured `ARTIFICIAL_ANALYSYS_KEY` in the ignored local
`.env`; `ARTIFICIAL_ANALYSIS_API_KEY` is also supported. Cache one response per
run, attribute the source and date, and send no exam, answer, rubric, score or
institutional data to that service. Keep external model-family variants and
hosting metrics separate from our experiment scores and Swiss AI measurements.

For harness presentation plots and dashboards, Artificial Analysis reference data
is REQUIRED (explicit user instruction, 14 November 2026). Attribute its dated
snapshot, expose model-family/reasoning-variant matches and unmatched models, and
keep its external indices separate from local exam scores. Plot validated grades;
compare configurations on identical model–paper–question pairs, showing sample
counts. Merge compatible accepted grades into their actual configuration; label
all baseline grades Baseline, regardless of collection date (explicit user
correction, 14 November 2026). Keep provenance internally; exclude unanswered
policy-zero placeholders. Group datasets by verified course, with equal course
weight within each model, and use matched scores in the matrix. Lead with tool
ablations and course effects, with named dataset drilldowns; place the full
model/configuration matrix in a secondary
view. Use peer presentations to improve communication, not to rank unlike exams.

Report synthetic checks separately from real-data execution. Consult the
supervisor's exam-scoring toolkit and `docs/ADAPT_AN_EXAM.md` when implementing
scoring compatibility; do not infer its schema or run its demo on real data.
For library/framework/SDK/API/CLI/cloud-service documentation questions, use
Context7: resolve the library ID first, then query the relevant documentation.
This is unnecessary for standard-library scripts and general business logic.
