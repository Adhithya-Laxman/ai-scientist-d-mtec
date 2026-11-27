# Task 2 optimizer implementation notes

Reviewed 2026-11-21 against the original papers and official source. This is an implementation recommendation, not evidence of exam-score improvement. No provider calls, benchmark runs, retrieval rebuilds, or private document inspection were performed for this review. The existing runtime and baseline remain outside this document's edit scope.

## What the original methods actually implement

| Method | Original mechanism | Small bounded adaptation here |
| --- | --- | --- |
| ADAS / Meta Agent Search | A meta-agent writes executable agent code using an archive of previous designs and fitness; novelty reflection precedes validation evaluation and error repair. | Archive-conditioned proposals that select an existing workflow and bounded prompt edits. No generated Python execution. |
| ProTeGi | Labeled minibatch errors produce textual critiques; corrective prompt edits and paraphrases expand a beam; a budgeted selector ranks candidates. | Synthetic labeled error traces feed a distinct critique, edit, and paraphrase sequence; retain the parent and rank candidates on matched synthetic cases. |
| Meta-Harness | A coding agent selectively inspects prior source, scores, and full execution traces in a filesystem, then edits harness code. Search has no fixed parent-selection rule. | Keep queryable synthetic traces and failures, but constrain proposals to a fixed policy schema. A fixed beam and summarized proposer input are additional restrictions. |

These are different outer-loop algorithms. Combining their ideas does not reproduce all three. Label the implementation **bounded ADAS/ProTeGi/Meta-Harness-inspired policy search**, and list every omitted mechanism in experiment metadata. Task 1 owns the answer-time critic/refinement mechanism; Task 2 optimizes a reusable policy before a final solve. [ADAS paper, §§3–4](https://arxiv.org/html/2408.08435v2), [ProTeGi paper, §2](https://aclanthology.org/2023.emnlp-main.494.pdf), [Meta-Harness paper, §3](https://arxiv.org/html/2603.28052v1).

Official source snapshots checked:

- ADAS: `2702bee8fefda42255efc5be9f60e3bd3db96ae4`.
- Microsoft LMOps: `6f53ef41c951de0962bbf27fe3f5819eabc8ce0e`.
- Meta-Harness: `f805ad3aa4ada290458c1e0deadbe132fbbdea4e`.

The ADAS MGSM implementation uses two proposal-reflection calls, dynamically installs a generated `forward` function through `exec`, and has a configurable debug loop whose default is three attempts. The paper describes up to five refinements; do not silently equate source defaults with the prose algorithm. It evaluates a fixed seeded validation subset during search and a separate test subset afterward. A generated program is substantially more expressive than an enum policy. [Official ADAS search source](https://github.com/ShengranHu/ADAS/blob/2702bee8fefda42255efc5be9f60e3bd3db96ae4/_mgsm/search.py).

The official ProTeGi optimizer samples labeled prediction errors, asks for reasons, applies corrections to the task section, then generates variations that preserve meaning. It adds the original prompts to the expanded candidates. Replacing this sequence with one generic “improve the prompt” request loses its defining feedback operator. Its official main loop selects on training data but also writes test scores every round; that reporting pattern should not be copied into an experiment claiming an untouched final test. [Official operators](https://github.com/microsoft/LMOps/blob/6f53ef41c951de0962bbf27fe3f5819eabc8ce0e/prompt_optimization/optimizers.py), [official main loop](https://github.com/microsoft/LMOps/blob/6f53ef41c951de0962bbf27fe3f5819eabc8ce0e/prompt_optimization/main.py).

The current official Meta-Harness classification controller explicitly separates validation-only evolution from final testing. It writes an `in_progress` finalization marker before testing, blocks later evolution when that marker becomes `complete`, and supports retrying incomplete finalization. Its guard does not block evolution during incomplete finalization; our boundary should be stricter and freeze at first test access. This released state machine does not establish which revision the original paper used. Its README calls the release a cleaned-up version and reports limited testing. [Official controller](https://github.com/stanford-iris-lab/meta-harness/blob/f805ad3aa4ada290458c1e0deadbe132fbbdea4e/reference_examples/text_classification/meta_harness.py), [official release note](https://github.com/stanford-iris-lab/meta-harness/blob/f805ad3aa4ada290458c1e0deadbe132fbbdea4e/README.md).

## Minimum complete implementation

The core seam can remain `search(evaluate, seed) -> frozen policy + history`, with an injectable proposal callback. The evaluator, rather than the proposer, owns execution, scoring, case identity, and authoritative usage. An asynchronous callback is suitable for the existing runner. Fake callbacks must exercise the same search code as live adapters.

1. **Freeze the search specification.** Record seed policy, policy schema, source/prompt hashes, synthetic generator version, family split, ordered case IDs, scorer, objective, allowed capabilities, model identities, generation settings, budgets, and selector schedule. Changing any value creates another search identity.
2. **Validate policy before execution.** Accept only known fields and existing allowed workflows. Intersect workflows with the specification's tool permissions: a non-web workflow can still enable calculator/check/revision behavior that the seed did not permit. Context corpus, retrieval, data access, output schema, scorer, provider configuration, and budget enforcement are immutable infrastructure.
3. **Expand from actual synthetic errors.** Give the proposer the parent policy, labeled training failures, relevant successful/regressing traces, and archive evidence. Store critique separately from its corrective edit. Generate a separately tagged paraphrase; do not claim its meaning is automatically verified. Keep the parent in the candidate pool, deduplicate by canonical policy hash, and reject invalid proposals before evaluation.
4. **Use matched selection.** Start with full evaluation of a small beam on fixed synthetic training cases. If successive selection is needed, freeze nested case subsets and evaluate every survivor and incumbent on the same ordered cases at each rung. Rank within the rung; never compare unadjusted means from different case sets. Name a custom successive-halving adaptation honestly; it is not automatically ProTeGi's UCB or successive-rejects algorithm.
5. **Retain evidence, including losses.** Each archive entry records parent hash, operator, proposer identity, policy, evaluation request identity, split/rung, ordered case IDs, per-case score/status, prompt/tool/output trace, cost, timing, and failure. A transport failure is not a successful zero-cost experiment. A genuine scored zero is not a missing result. Keep regressions available for diagnosis.
6. **Select and export.** The chosen pilot ranks candidates repeatedly on the development split; label this adaptive development, and export the selected policy/specification hashes before final test. For a stricter alternative, rank a frozen training-selected shortlist plus seed once on independent development cases. On ties prefer the incumbent; a stricter coverage or regression constraint must be predeclared. Freeze before any final-test request. Resume may finish pending evaluations, but must not add proposals after finalization.

The coordinating agent chose two expansion rounds, two children, and beam width two for the first bounded setting. These are pilot settings, not paper-derived constants. Allowed workflows are the existing `harness-v1` and `harness-v1-nocheck`, with calculator capability fixed and C3 held constant within each study. The live plan must state its request/cost estimate. Do not inherit these bounds as restrictions on the preserved baseline. A repeated policy reuses the same specification + policy + split evaluation identity rather than spending another evaluation merely because its parent/operator differs.

The implementation plan evaluates one workflow child and the final output of one critique → correction → paraphrase path per round. It does not evaluate the intermediate corrected prompt as a separate beam candidate. This is narrower than ProTeGi's expansion pool. The selected beam is the best two complete candidates; the seed remains eligible in the archive and preferred on a full tie, but need not occupy a beam slot after a loss. Invalid/failed candidates stay archived and cannot win.

## Independence, leakage, and proxy failure

Training examples and labels may inform search. The selected pilot repeatedly ranks candidates using development data; this is adaptive development even when only aggregate scores enter proposer feedback. It does not provide independent validation. A stricter alternative uses training for expansion/beam search, development once for a frozen shortlist, and final test after export. Both need an untouched final test. Group near-duplicate templates and problem families across splits before generating instances.

Never give the search proposer or answer-time critic final-test answers, rubric feedback, grades, `is_correct`, or final-test execution traces. A held-out score used for another edit becomes development evidence. The optimizer's archive should contain synthetic content only; local access permission does not imply permission to transmit protected exam artifacts to an optimizer endpoint.

Separate semantic correctness from format/checker proxies. Synthetic scoring should include externally computed correct answers or independently specified assertions, not merely successful JSON parsing, citation presence, calculator use, or the model's confidence. Include correct answers that are revised incorrectly and intentionally misleading but well-formed answers. Reject candidates with missing, duplicate, mismatched, nonfinite, or incomplete metrics instead of averaging the remaining successes. Report coverage independently of paired scores.

Prompt edits can memorize synthetic labels, exploit case IDs, or tell the solver to game the evaluator. A restricted JSON schema does not prevent this. Keep scorer/rubric paths inaccessible, use new held-out families, inspect the final short policy for sample-specific branches or answer strings, and preserve the original output contract outside editable text. Treat synthetic gains as evidence of search behavior until a frozen policy is tested on separate real material.

Use a shared frozen learned policy for the first across-model comparison. A policy optimized separately for each model confounds the model comparison with optimization effort; report it as a separate condition with matched search budgets. Report per-model losses as well as the average. ADAS and Meta-Harness report transfer experiments, but their results do not establish transfer for this cohort, prompt schema, or compute budget. In particular, ADAS's ARC transfer selection uses agents ranked by source-model test accuracy; that is not a reason to choose this pilot by observed benchmark score. [ADAS paper, §4.3](https://arxiv.org/html/2408.08435v2).

## Cost and the later one-paper pilot

Count proposer, critique, edit, paraphrase, solver, checker, finalizer, judge, tokenization, retries, and failed requests. Keep search/preparation cost separate from deployed per-question cost, and state any amortization horizon. A rough selection estimate is `sum(candidates_at_rung * cases_at_rung * realized_calls_per_case)`, plus proposal and development/final-test calls. Persist actual tokens, reasoning budget, provider latency, and awake elapsed time independently. Equal requests do not imply equal compute.

The later authorized pilot should reuse the existing official frozen preparation for Paper 1, the original model cohort/endpoints and per-model budget policy, a new harness-only experiment identity, and the single shared 45-total-requests/minute limiter. Do not regenerate grading artifacts, choose a paper by its score, rebuild retrieval, or modify the still-running original trial. A one-paper pilot establishes integration and a paired local result; it does not create an untouched generalization test if that paper has already informed development.

No private metadata counts were needed to establish this architecture. Any later structural diagnostics must emit counts/flags only and keep filenames, inventories, questions, answers, rubrics, and raw traces local and out of tracked documents.

An initial public synthetic seam suite can use nine invented cases: one MCQ, one matching object, and one finite textual conclusion in each of three family-disjoint splits. Vary correct MCQ letters and matching maps so a constant answer cannot win. A finite text conclusion checks the `other` answer contract; it does not validate arbitrary free-text rubric scoring. The standalone per-case adapter also does not establish the full-paper C3 locator/page/dependency path. A final-test winner score alone cannot establish a held-out gain over the seed unless both frozen policies are evaluated on the same held-out roster.

## Public seam checks before live use

These are behavioral requirements for the agreed synthetic TDD seams, not additional code in this research change:

- An evaluator spy observes the same ordered case IDs per candidate/rung and never receives a final-test split during search.
- A labeled fake failure produces a critique, corrective edit, and separate paraphrase; the archive retains the parent and regression.
- Unknown policy fields, forbidden capabilities, and modified immutable configuration fail before an evaluator call.
- A higher-scoring incomplete result, NaN, mismatched IDs, duplicate IDs, or missing cost/status cannot displace a complete incumbent.
- Ties and true regressions retain the incumbent under the declared objective; real scored zeros remain valid observations.
- Restart uses persisted callback identities and completed evaluations; interruptions do not reset retry budgets or lose incurred cost.
- Final-test access requires a frozen export; finalization prevents further proposals and permits only completion of interrupted test work.
- Synthetic public fixtures cover arithmetic, structured output, unsupported tools, critic-induced damage, and family separation without loading project datasets.

Not checked: live adapter behavior, model transfer, real-data score improvement, or provider-cost forecasts. All remain experimental until the separate authorized run completes.
