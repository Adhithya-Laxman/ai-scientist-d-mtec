# Harness C3 integration

Reviewed teammate branch `origin/harness-c3` at `1af9851` on 19 November 2026.
`git pull --ff-only` left `main` current and fetched that branch. Its compatible
changes were ported into the existing working tree, preserving local calculator,
request-journal, continuation and image-store work.

C3 can help when a solver picks the wrong printed question, loses earlier shared
context, or copies an MCQ example into an open answer. These are implementation
reasons to test it, not evidence of a measured score improvement here. The
teammate's reported results have not been independently reproduced.

## Included as an explicit new configuration

Add `--harness-c3` to `scripts/run_harness.py`, `scripts/run_harness_matrix.py`,
or `scripts/run_cached_harness_matrix.py` **when a new experiment is authorized**.
The cached matrix runner also now accepts the teammate's `--models` subset
selection, validated against the frozen parent cohort.

- Question-label/type outlines distinguish internal IDs from printed numbering.
- Literal first-word locators are requested from the designated author using
  question input alone. Every complete quote must occur in question order;
  validating a prefix and accepting an invented suffix is forbidden. This proves
  literal presence, not that the author associated every label correctly.
  The frozen guide order is assumed to match paper order; this is not independently
  verified. If ordered quotes fail validation, only the label outline is used.
- Locator preparation uses the shared runner and its existing rate, transport
  and schema limits. Its cache binds question fingerprint/text, labels, author
  and prompt. Concurrent cases share one preparation; a failed preparation is
  cached as an outline-only fallback instead of resetting its attempt allowance.
- Papers of at most six pages stay whole. Longer papers retain mapped shared
  pages, dependencies and earlier sibling parts. `P2Q4b` groups with `P2Q4a`,
  rather than all questions in `P2`. Ambiguous parent IDs receive the whole paper.
  Retrieval preparation continues to use the original target packets.
- JSON examples match the answer type. Drawing requests ask for a description
  with axes, labels and relationships, without generating missing visual facts.

The harness name gets a `-c3` suffix; matrix configs record
`question_context: c3-literal-v2`. Both retain source hashes. Resume and recovery
reject mixing this condition with an older configuration. Without the flag,
existing prompt text and packet selection remain unchanged.

## Deliberately retained existing behavior

| Teammate component | Integration decision |
| --- | --- |
| Generated figure descriptions for text-only models | Initially excluded on 19 November (`AGENTS.md` asks for literal text). **Integrated later (commit `e3de3e0`, 27 November):** with `--harness-c3`, text-only models now receive figure descriptions from the designated author, cached under `data/cache/figure_descriptions/`; vision models still receive the page images. See `stage.py` (`_figure_descriptions`). |
| Extra short-answer retry after incomplete replies | Excluded: the branch adds an independent request and can prefer a longer failed reply. Keep existing bounded continuation; no new solver/recovery allowance or successful-answer replay. |
| Request-image store | Keep the existing hash-verified, private, atomic content-addressed store; replacing it would conflict with the storage format already in use. |
| Mac-specific Chrome path | Unrelated to this Linux harness integration; omitted. |
| Grading, references, model IDs, calculator/Web rounds and quotas | Preserved. C3 is a solver-input configuration, not a grading change. |

Cold locator preparation adds author work, and larger question packets may add
input tokens or hit model limits. They use existing safeguards; C3 does not raise
any allowance. Compare both coverage and cost alongside exact matched-cell scores
before claiming a benefit, including losses and uncertainty.

## Current experiment

No active runtime, frozen controller, manifest, checkpoint or request budget was
changed. C3 is available in the host implementation for a separately recorded
future run; it has not been injected into the running scientific-calculator
trial or used to replay its successful answers. No real-document processing or
provider inference was performed for this integration.

Synthetic tests cover typed prompts, literal quote rejection, page/context
selection, unchanged legacy behavior, cached preparation, mocked solve/grading,
configuration identity and incompatible resume/recovery rejection.
