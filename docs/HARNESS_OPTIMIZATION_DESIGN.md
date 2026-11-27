# Bounded harness optimization design

Design reviewed on 2026-11-21. This document describes the optimization track;
implementation and live execution require their own verification. It does not
claim reproduction of ADAS, ProTeGi, Meta-Harness, or a measured exam improvement.
The baseline and its active frozen runtime remain separate experiments.

## Small interface and ownership

The optimization module owns a small interface:

```python
await search(repo, run_id, spec, propose, evaluate, resume=False)
export_winner(repo, run_id)
```

`spec` freezes the seed policy, synthetic sample identities and family splits,
scorer version, model configuration, allowed policy edits, search schedule, and
code/prompt hashes. `propose` and `evaluate` are injected async callbacks. The
module does not load exam documents, create model clients, implement a solver,
modify a scorer, or execute generated code. Synthetic adapters and the existing
harness adapter exercise the same interface independently of runtime checking
and evaluation-reporting work.

The callback contracts are:

```python
await propose(stage, parent_policy, history, identity)
# gradient -> {"feedback": str}
# workflow/edit/paraphrase -> {"policy": policy, "feedback": str}
await evaluate(policy, ordered_roster, split, identity)
# {"samples": [{"id": str, "status": "success" | "failed", "score": number,
#               "maximum": number, "trace": JSON, "usage": JSON,
#               "elapsed_seconds": number}]}
```

Policy evaluation identity binds the complete specification, normalized policy,
split and ordered roster. Identical policies reuse that identity across rounds;
proposal identity additionally binds its frozen round, parent and operator.
Freeze a round's history before its first callback so restart cannot change its
identity by incorporating children that completed before the interruption.

The proposal callback receives only synthetic training feedback and permitted
synthetic history. The evaluation callback receives a normalized policy, an
ordered sample roster, split, and deterministic evaluation identity. Repeating
that identity must resume the same durable work, including consumed attempts;
it must never grant a fresh allowance. A callback without that guarantee cannot
be automatically retried after an interrupted invocation.

The developer owns optimizer source, tests, and the minimal policy adapter. The
architecture reviewer owns this document. The root coordinator owns selection of
the authorized local paper, live configuration, rate-sharing verification, and
launch. Research review checks experimental claims and leakage controls.

## Editable policy

Use a strict JSON object with a schema version, an allowlisted existing workflow
name, and role prompt edits. Reject unknown fields and roles, invalid types,
unavailable workflow names, and executable/code-loading instructions as policy
fields. Prompt edits are inert text supplied to existing model calls. The policy
does not interpret them as Python, shell, imports, file paths, tool definitions,
or scorer changes; harmless code examples inside instructions remain text.

Allowed role edits target existing solve, direct, check, and format instructions.
The initial search uses two rounds, two children and beam two. Workflow proposals
select `harness-v1` or `harness-v1-nocheck`; calculator access remains enabled in
both. The C3 condition stays fixed for the study. Tool permissions, context policy, C3 condition,
calculator implementation, grading, provider settings, retries, and transport
allowances remain outside the editable policy. If a future experiment varies
these, its specification must explicitly declare the new condition.

The ADAS adaptation is bounded workflow proposal and archive feedback. The
ProTeGi adaptation is explicit training-error critique, prompt correction and
paraphrase through the existing pipeline call adapter. The
Meta-Harness adaptation is durable synthetic policy/score/trace history. No
arbitrary agent program generation or full paper replication is included.

## Synthetic evaluation and selection

Assign stable sample IDs and family IDs before search. Split by family; reject
cross-split identity or family overlap. Changing content under the same sample
ID changes its hash and invalidates resume. Search may use training feedback;
development results select among candidates according to the frozen objective.
Repeated development ranking is part of optimization, not independent evidence.
Keep the test split inaccessible to proposal callbacks and search selection.

Every candidate/rung must evaluate the same ordered sample roster. Results carry
sample ID, status, score/maximum, trace identity, usage, and elapsed time. Reject
duplicate, missing, foreign, or incomparable sample identities and non-finite or
out-of-range scores. Operational failures remain explicit outcomes in the full
roster and do not disappear from denominators. A scorer must define failure
scoring and weighting before search; the optimizer must not invent them.

Keep the seed in the archive and eligible for selection. Archive invalid
proposals, evaluation failures, all candidate scores, and per-sample gains and
regressions. Initial deterministic selection ranks mean normalized development
score, successful-sample coverage, total training/development attempts (falling
back to reported requests), total prompt/completion tokens, and finally stable
candidate order. Unknown resource values rank after known values. The seed is
first and survives a full tie. No completion-order tie-break is used. Do not promote an incomplete candidate over a
complete incumbent through a smaller denominator.

Freeze the winner and all input identities before held-out testing. Persist a
one-use finalization marker before scheduling test work. The same test identity
may resume its consumed work; a second test or further search from the finalized
experiment is rejected. Test results never feed the proposer. Fresh experiments
must record lineage rather than silently resetting this state.

## Durable archive and accounting

Use existing private-path validation, canonical fingerprints, atomic JSON writes,
and an exclusive run lock. An immutable specification binds source code, policy,
sample/scorer/model hashes, seed, splits, and schedule. Reserve each proposal or
evaluation identity durably before invoking its callback, then save its terminal
result and trace hashes. Resume validates the specification, archived hashes,
and existing reservations before doing any new work. Do not turn an interrupted
or failed reservation into an unrecorded new candidate or request identity.

Keep complete synthetic traces local and queryable through the archive. Real
exam prompts, answers, rubric feedback, and result traces never enter optimizer
history or tracked documentation. Real-run artifacts stay in ignored private
paths. Report metadata, counts and hashes without exposing their contents.

Report one-time proposal/search evaluation costs separately from final harness
costs. Preserve raw timestamps; apply only confirmed suspend intervals to awake
elapsed reporting, consistently for baseline and harness. Provider latency is a
separate metric. Archive actual request/attempt and token usage, not only planned
budgets or successful responses.
Keep unavailable usage values explicit as unknown; do not substitute zero.

## Minimal harness adapter

Use `run_harness -> solve_paper -> _Calls -> run_prepared`. The existing runner
already owns model requests, durable attempt journals, budgets and retries; the
existing harness runner preserves parent baseline answers and frozen guides.
Avoid changing the `benchmark_refresh` controller or its active runtime;
existing frozen grading helpers may be reused by a separate pilot adapter.

`run_harness` validates the complete frozen export against its source archive,
then passes its normalized policy through `solve_paper` to `_Calls`.
Select only the allowed existing `Variant`; do not add a second graph
or implement the runtime track's critic. Apply role edits once, before actual
prompt hashing and request construction. Step-family routing must handle tool
rounds, bounded revisions and schema correction consistently. Freeze the full
policy and its search/export hashes in run configuration. The full policy hash,
edited prompt, variant name, model and input determine each child request ID.
Unoptimized callers retain their existing configuration and prompt behavior.

Use the same shared `Execution` for author, proposer, evaluator, solver, judge,
tokenizer and preparation requests. Each of the three authorized independent
credentials remains capped at 15 starts/minute; use the same persistent quota
directory as concurrent existing work, so all roles share at most 45 combined
starts/minute. Never create a second uncoordinated quota store or reset existing
quota files. Existing per-request retry limits remain in force.

The pilot is a separately identified harness-only run with frozen policy and
unchanged grading artifacts. A one-paper result can establish execution and
local paired measurements; it cannot establish generalization, especially if
that paper previously informed development. Synthetic tests establish behavior
and synthetic performance only.

If a separate corrected grader is required, snapshot and hash its trusted source,
grading artifacts and comparison rows before launch. Apply it only in the new
pilot process. Compare exact matched model/paper/question cells under the same
grading policy; keep other grading conditions separate. Preserve missing cells
as coverage gaps and genuine zeros as measured outcomes. Do not regenerate
baseline answers or change an existing runtime to complete a comparison.
The grading packet must preserve the complete saved structured answer, including
its final answer and unit as well as the worked solution.

## Required checks before launch

- Synthetic callback tests cover allowed-policy validation, stable sample IDs,
  family separation, deterministic selection, failed/invalid candidates and
  retained regressions.
- Interruption/resume tests demonstrate no new callback/request allowance for
  existing identities, immutable configuration checks, and one-use finalization.
- A mocked harness integration verifies policy identity and actual request text,
  unchanged legacy requests, shared execution use, baseline preservation, and
  changed-policy resume rejection.
- Live preflight verifies the separate run identity, policy/source hashes,
  private output paths, original runtime preservation, and shared quota path.

No new framework, dependency, unrestricted code evolution, new critic,
retrieval corpus, plotting system, or model-specific search is required here.

## Operational entry point and independence

Run the authorized study with the project environment and frozen source imports:

```bash
.venv/bin/python -m ai_scientist_harness.optimizer_command --repo /path/to/repo --run-id unique-study-id
```

After an interruption, use the same command with `--resume`. The command runs
synthetic search, freezes its policy, evaluates the reserved synthetic test, and
starts the separate harness-only pilot. It shares the existing three credential
quota files, limits each credential to 15 starts/minute, and pauses new post
admissions below 5 GiB free disk space. Already accepted calls may continue.
Freeze source imports and verify original-runtime and baseline hashes before
launch; record the launch reservation and process identity in private artifacts.

Task 2's proposal/evaluation callbacks can be tested and used independently.
The real pilot reuses the existing C3/runtime and comparison helpers; it does
not depend on implementing the new Task 1 critic or Task 3 evaluation track.
The nine invented synthetic cases establish integration behavior only. Neither
their scores nor the inspected one-paper pilot establish a general score gain.
