# Global hybrid harness implementation plan

> **IMPLEMENTATION AND SCOPED EXECUTION AUTHORIZED — 21 NOVEMBER 2026.**
> The human explicitly authorized implementation, independent multi-agent review,
> and then course practice followed by full papers 1, 3–8, then 19 and 20 after all launch gates.
> Preserve existing baselines and old workers/results. No extra matched exam
> controls. Use the shared 45 provider starts/minute ceiling, ten-second live
> dashboard, and thirty-minute chat monitoring once paper runs begin. Earlier
> documentation-only holds are superseded by this direct instruction.
> The [design-session record](HYBRID_TOOL_SEARCH_DESIGN_SESSION.md) preserves
> the confirmed choices.

Updated 22 November 2026. The latest human scope excludes Paper 2 and adds
Papers 19 and 20 after Papers 1 and 3–8: nine papers and 27 selected workflow runs.
All other approved limits and the existing adaptive output allocation remain fixed.

Updated 21 November 2026. This is a specification of future work, not a claim
that the new capabilities exist. The research rationale remains in
[the paper review](research/HYBRID_HARNESS_PAPER_REVIEW.md) and
[paper-to-code notes](research/HARNESS_OPTIMIZER_IMPLEMENTATION_NOTES.md).

## Agreed scope and execution boundary

Latest human amendment, 22 November 2026: **12 questions per course**, six coaching and six selection, each with two easy/two medium/two hard. This supersedes the earlier 18-case size. Preserve prior generated cases and spending as lineage; revalidate the reduced suite before practice. Historical test/launch evidence below remains evidence for its original frozen version.

- Per course: 12 course-relevant synthetic questions, split into 6 coaching and
  6 held-out selection questions. Each group has 2 easy, 2 medium and 2 hard
  questions, with disjoint problem families across groups. The human replaced
  the earlier 27-case/three-stage proposal with this bounded two-stage design.
  Select the top 3 workflows on the held-out six, not the coaching six.
  These selection results are not an independent final test of the winners.
- Keep these practice-set sizes fixed and the search finite so preparation
  leaves time for the exam study. The human explicitly reaffirmed this priority.
  Fix total evaluations, proposal/re-evaluation counts and spent-attempt limits
  before launch; a 10-step per-answer limit alone does not bound the full search.
  Do not expand cases, restart search or repeat selection automatically to
  chase a better score. Implement the fixed pass/step/retry limits below.
- The human rejected the proposed four-hour cutoff: use no fixed wall-clock
  deadline. Preserve finite case/pass/step/retry limits and admission safeguards.
  Batch all independent model/question jobs within each frozen-policy pass;
  for one workflow, 6 models x 6 questions gives 36 independently queued jobs.
  Avoid sequential question barriers. Preserve the shared limiter and existing
  in-flight bound; concurrency does not grant additional quota or guarantee
  45 completed answers per minute.
- Explore all 8 calculator/web/RAG subsets, each with basic review off/on:
  at most 16 starting workflows when approved context is available. For a paper
  without approved context, skip every RAG-containing subset entirely: only
  `none`, `calc`, `web`, `calc+web` remain, each with review off/on (8 workflows).
  Record the excluded RAG rows as not applicable, not failed or graded zero.
  Do not execute them as duplicate non-RAG recipes. C3 stays fixed. Each eligible workflow sees
  the same common practice roster; availability does not force tool use.
- Prepare web evidence once per question, freeze ordered results, snippets,
  fetched pages and fallback status, and share that question's snapshot across
  all models and web-enabled workflows. Non-web workflows receive none of it.
  Pin query/preparation versions; use only question/permitted context, never
  grading references. Selection snapshots remain outside coaching history.
  Further permitted lookups stay within the frozen question source pool; no
  per-model live fetches or live escape on cache misses. This shared-question
  snapshot mode differs from historical dynamic web search; report that
  difference in historical comparisons. A mutable cache alone is insufficient.
- Reuse the existing approved real course-to-RAG mapping, documents, index and
  compatible artifacts after integrity/exclusion checks; no new document
  selection, corpus indexing or re-embedding. Reuse compatible per-question
  evidence; prepare missing question evidence once from the existing index
  within the declared budget. Practice uses isolated synthetic documents and
  frozen resources instead; tests never rebuild or alter the real index.
- Search may change instructions and choose among declared workflows. Maintain
  cumulative coaching evidence; make at most one consolidated update per starting
  workflow after all 9 questions across all 6 models are accounted for. The human
  accepted this recommendation after reconsidering per-question updates. The one
  update is also the final consolidation; it is not followed by another edit.
  Persist feedback as outcomes arrive, without modifying the in-flight policy.
- Re-evaluate the proposed edit once on all 6 coaching questions across the six
  models. Reuse matching cached outcomes for an unchanged/duplicate policy.
  Require improved overall
  score; retain the incumbent on a tie. The human accepts overall gains that
  include individual question losses, provided every regression is recorded.
  Resource-limit violations or answer leakage disqualify a candidate regardless
  of score; an aggregate gain cannot override those safeguards.
- Weight each synthetic easy question by 2, medium by 2.5 and hard by 3.
  With 2 questions of each difficulty, each split has 15 available weighted
  points. Normalize correctness against each question's frozen marking guide
  before applying its weight, then average model scores equally across the panel.
- Award written answers partial credit for correct reasoning and correct
  subparts even when the final answer is wrong, according to a marking guide
  frozen before coaching. The coach/candidates cannot change that guide.
- Keep the top 3 distinct tool subsets per course, taking the better review
  setting within each subset. Only those 3 frozen workflows enter the actual
  exam stage, shared across all eligible models, with separate answers/grades.
  Apply the paper's predeclared resource eligibility before choosing the three;
  choose three from the full frozen ranking after filtering eligibility, rather
  than filtering an already selected top three. No-context papers get three
  distinct non-RAG subsets.
- The real exam study covers complete papers 1, 3–8, then 19 and 20, not a small prefix.
  Run one course at a time and one paper at a time within that course. Perform
  that course's practice/search once, freeze its ranking, then process its target
  papers sequentially; do not re-coach on intervening exam grades. Within the
  active paper, independent question/model/workflow jobs may run concurrently.
  Freeze course grouping and paper order from approved metadata before launch.
  Exclude Paper 2 and papers outside this nine-paper roster, retain existing quarantine/exclusion rules, and
  preserve every historical baseline/result. The six-model practice panel is
  separate from the previously agreed full eligible exam-model cohort.
- Use explicitly configured, bounded retrieval fallbacks, as requested by the
  human; report every exercise of a fallback. Preserve source/permission/hash
  checks and original allowances. Missing approved context is an expected
  eligibility skip, distinct from an unexpected failure of a configured retriever.
  If every configured fallback fails, continue solving with the remaining
  permitted tools and explicitly mark retrieval unavailable/degraded. Preserve
  the answer and failure provenance; never fabricate supporting evidence.
- Rank held-out selection results by higher weighted score, then fewer failed
  answers, then fewer model requests. If those still tie, the human prefers
  more harness components. Keep accuracy ties visible; component count is a
  preference, not an accuracy gain. Count calculator, web, RAG and review once
  each when enabled; repeated calls add nothing. Exclude C3, which is fixed.
- Permit at most 10 model decision steps per question, including initial
  solving, tool follow-ups and final review, with earlier stopping allowed.
  The precise accounting of formatting/tool operations remains to be frozen.
- Role repair allowances are one retry for solving and judging (2 attempts
  including the initial call), and two for the coach (3 attempts total). Use
  structured failure/correction feedback for repairable outputs. A valid low
  score is not a reason to retry. Preserve shared quota and durable spent counts;
  these future-study limits do not rewrite budgets of any frozen historical run.
- For retrieved-evidence overflow, remove lowest-ranked chunks first, as agreed
  by the human. Keep the question/shared instructions, policy and required answer
  allowance intact, with deterministic ordering and explicit omitted-evidence
  provenance. This does not authorize dropping the coach's earlier case history.
- Coach-history projection may reduce detailed traces to concise per-case
  feedback while preserving the initial policy, all 6 coaching-question contexts
  and complete 6-model scorecards. Retain full raw traces on disk. The single
  consolidated coach update already is the final all-question synthesis; no
  additional per-question policy edits or extra final call are implied.
- Generous token use stays within verified model limits. Preserve 45 total
  provider starts/minute through the same three credentials/shared quota files.
- Use a fixed initial practice panel of 6 models, one each from Gemma,
  Apertus, DeepSeek, GLM, Meditron and Qwen. The human replaced the proposed
  three-model panel with these six families. Once implementation is approved,
  prioritize their integration and course-specific practice before expanding
  to the remaining exam models. Exact deployment eligibility is a separate gate.
- Use one fixed DeepSeek coach to propose shared instruction/workflow changes.
  Evaluate proposals across the six-model panel; the coach does not accept its
  own edits by opinion. Freeze its exact deployment and revision before search.
- Mark exact/numeric synthetic answers with deterministic checks. Use the
  existing Qwen judge with a fixed marking guide for written/semantic answers.
  DeepSeek's coaching opinion does not replace these acceptance scores.
- Generate practice material in a separate DeepSeek role from an approved
  course-topic outline. Automatic checks verify calculations; Qwen separately
  checks written answers and marking guides before freezing the suite. Held-out
  exam questions/solutions are excluded. This is an agreed future pipeline,
  not permission to read course documents or start generation now.

The stopped Task 2 pilot, its frozen source, baseline and spent requests stay
preserved. The pilot monitor is paused. The original scientific-calculator
trial is outside the scope of this stop/change. Changed tools, prompts, data,
scoring or budgets require a new identity and separate outcome directories.
No historical launcher may be replayed. The two synthetic stages and the real
exam are separate; exam grades never guide coaching or shortlist selection.
There is no additional reserved synthetic test in the agreed 12-case design.

## Priority practice panel — requested, eligibility not yet frozen

Choose the largest verified eligible model from each requested family within
the approved endpoint/credential boundary. This means deployment availability,
exact identity, serving limits and permitted data use must be established;
a model card or registry entry alone does not establish eligibility. Compare
total parameters separately from active parameters for mixture-of-experts
models. Larger size is a selection preference, not a performance guarantee.

The following candidates were found in the existing source registry on
21 November 2026; this table is a planning record, not an executable roster:

| Family | Candidate registry key | Exact registered deployment ID | Selection status |
|---|---|---|---|
| Gemma | `gemma4-31b` | `CSCS-Inference/google/gemma-4-31B-it` | 31B candidate; verify access/limits before freezing. |
| Apertus | `apertus-v1.5-70b` | `CSCS-Inference/swiss-ai/Apertus-v1.5-70B` | 70B candidate; equal-size thinking/template variants are distinct identities, not larger models. |
| DeepSeek | `deepseek-v4.1-flash` | `RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash` | Human-approved replacement for Kimi; verify size, access and deployment limits before freezing. The dated `-1017` registry entry is a separate identity, not an automatic fallback. |
| GLM | `glm-5.3` | `CSCS-Inference/zai-org/GLM-5.3` | Full-model candidate; verify parameter count and eligible alternatives rather than inferring size from the version. |
| Meditron | `meditron3-70b` | `RCP-AIaaS/OpenMeditron/Meditron3-70B` | 70B candidate; verify access and deployment limits. Upstream card redirects do not authorize changing this serving ID. |
| Qwen | `qwen3.5-397b` | `RCP-AIaaS/Qwen/Qwen3.5-397B-A17B` | Largest explicitly sized Qwen in the existing registry: 397B total / 17B active; access remains unverified. |

Public checks: [CSCS current models and removed deployments](https://docs.cscs.ch/services/inference/api/#available-models-and-pricing),
[Qwen model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B),
[Meditron model card](https://huggingface.co/EPFLiGHT/Meditron3-70B).
The CSCS documentation describes a different public base URL from the existing
registered study endpoint; it supplies removal evidence, not permission to
migrate endpoints, replace IDs, change precision or use different credentials.
No authenticated catalogue, tokenization or inference calls were made for this
planning update. The human approved DeepSeek instead of the removed Kimi
deployment on 21 November. This resolves the family choice; exact eligibility
and size verification remain launch gates. Keep all six approved families;
any further family replacement requires an explicit design decision.

Use the same frozen panel and equal model weighting for every candidate within
a course. Priority changes scheduling, not score weight or tool allowances.
Account for panel-wide evaluations and all coaching/selection/exam calls under
the shared 45-start/minute ceiling. Six models do not receive six separate
quotas. Keep the policy shared across models within a course. The human selected
DeepSeek as the fixed proposer on 21 November; its provisional deployment is the
DeepSeek candidate above, subject to eligibility verification. Keep coaching and
solving as separate request roles with isolated working state and full shared
quota accounting, even when their deployment ID is identical. Coach feedback
must include the full panel scorecard without privileging DeepSeek's own solver
results. The human's belief that DeepSeek performs best motivated the choice;
this planning update does not establish that ranking. Synthetic grading uses
deterministic checks where applicable and the existing Qwen judge for written
answers, as explicitly agreed. Preserve the original judge identity
`qwen3.8-27b` / `SwissAI-Research/Qwen/Qwen3.8-27B`; the larger Qwen solver-panel
candidate is not a judge substitution. Freeze marking guides, score aggregation
and judge settings before candidate evaluation. Keep grading keys and private
judge state out of solver packets. Held-out selection and exam marking must not
become coaching feedback. Treat the same Qwen family's presence in the solver
panel as a potential judging-bias limitation, not independent human validation.

## Verified starting point

| Evidence in source | Consequence |
|---|---|
| `optimizer_runtime.synthetic_cases()` contains nine fixed invented examples, three per split. | The suite demonstrates integration; it provides little evidence of exam transfer. |
| `SyntheticStudy.make_spec()` allows `harness-v1` and `harness-v1-nocheck`, with C3 fixed. | Search currently has calculator-enabled choices, not web/RAG/combined conditions. |
| `SyntheticStudy.evaluate()` builds `_Calls` with no searcher or context modules. | Adding a workflow name alone cannot exercise retrieval. |
| Its score is exact equality of `answer['final_answer']` and a stored answer. | Reasoning, numeric equivalence, evidence support and citations are not assessed by this scorer. |
| `optimizer_command.run_study()` uses one practice model and launches the pilot when the final synthetic evaluation has status `complete`. | Transfer to the other models is unmeasured; a completed low-scoring test is not a quality gate. |
| `optimizer_pilot.run_pilot()` calls `run_harness()` without `modules_file` or `module_resources`. | The current pilot has no lecture-retrieval module. Its selected `harness-v1` has calculator/basic review, not web search. |
| `run_harness()` already accepts module plans/resources; `solve_paper()` accepts modules and creates a web searcher for web variants. | Extend these existing seams instead of building a second solver. |
| The pilot runs one optimized condition, without a new otherwise-identical unoptimized control. | Historical comparisons cannot isolate the effect of instruction search. |
| `optimizer_dashboard.py` currently fixes one study, Paper 1 and 440 eligible cells. | A new multi-condition study needs explicit condition-aware reporting. |
| The stopped pilot selected an existing review-enabled workflow with empty prompt edits. Both distinct policies scored 3/3 on development; recorded tokens broke the tie. | Do not describe this result as learned prompt improvement. Distinguish candidate entries from distinct evaluated policies. |
| `SyntheticStudy.propose()` sends only the last three designs and clips trace fields to 4,000 characters. | Earlier coaching evidence can be absent from the actual API request even though it exists on disk. |
| `optimizer._history()` drops candidate lineage; the proposal chain replaces its feedback field, and later history omits earlier stage feedback. | Removing clipping alone does not provide cumulative coaching memory. See the mandatory state workstream below. |

Inspect these functions and their callers before editing. Source paths below
are relative to the repository root; all real artifacts remain local/ignored.

Expected change surface: `src/ai_scientist_harness/optimizer.py`,
`optimizer_runtime.py`, `optimizer_command.py`, `optimizer_pilot.py`,
`optimizer_dashboard.py` and its HTML, their corresponding `tests/test_*.py`,
and this documentation. Prefer reusing `run.py`, `stage.py`, `graph.py`,
`modules.py`, `web_search.py` and the registered course-RAG interfaces; change
those shared modules only where a failing integration test proves a missing
seam. A separate pure synthetic-case module is justified if it keeps fixtures
out of orchestration. Changes inside frozen `results/**/runtime` are excluded.

## Scope and fixed contracts

1. **Condition describes tools; policy describes instructions/workflow.** Keep
   these separate. A proposal cannot enable an undeclared tool, change provider,
   change scoring, increase retries or choose a retrieval corpus.
2. Implement a strict condition object with exactly `id`, `calculator`, `web`,
   and `rag`. IDs and booleans must agree with this table; reject unknown fields.
   Review is a separate boolean, producing up to 16 starting workflows before
   the resource-eligibility filter below.

   | ID | Calculator | Web | RAG |
   |---|---|---|---|
   | `none` | no | no | no |
   | `calc` | yes | no | no |
   | `web` | no | yes | no |
   | `rag` | no | no | yes |
   | `calc+web` | yes | yes | no |
   | `calc+rag` | yes | no | yes |
   | `web+rag` | no | yes | yes |
   | `calc+web+rag` | yes | yes | yes |

   Use the existing calculator/web/review variants and registered RAG module
   seams to implement every row. Validate actual effective booleans and module
   descriptors; variant names alone are not proof. RAG is context injection,
   not a calculator flag. A policy may choose a declared workflow but cannot
   silently change its permitted resources.
   Bind a separate frozen resource-eligibility descriptor before dispatch.
   With no approved context, mark all four RAG-containing subsets (eight review
   variants) `not_applicable_no_context`; execute only the eight non-RAG variants.
   This does not mutate a declared `rag=true` condition into `rag=false` or
   reinterpret old frozen skips/results. A missing/corrupt configured artifact
   is a retrieval/integrity problem, not evidence that context was never available.
3. Preserve the existing search callback shapes:
   `propose(stage, parent, history, identity)` and
   `evaluate(policy, roster, split, identity)`. Bind the condition into the frozen
   specification and callback identities, including course and review setting.
   Retain all candidate histories and the per-course shortlist. Use the confirmed single-proposal/coaching-validation/selection schedule
   below with equal allowances; a separate global router is outside this plan.
4. Bind condition, C3/context strategy, normalized policy, tool versions,
   synthetic corpus/search snapshot hashes, scorer version, model configuration,
   input identities and budgets into configuration/export/request identities.
   Changed values must reject resume, not acquire fresh allowances silently.
5. Reuse `Execution`, `Pipeline`, `_Calls`, `run_jobs`, `run_harness`, registered
   RAG modules and the existing web transport/resource seam. No arbitrary Python
   generation, dynamic imports from policies or new agent framework.
6. Preserve legacy callers and saved configuration/request identities when the
   new condition contract is absent. Version new contracts explicitly; do not
   rewrite old saved objects to make them fit a new schema. Add a regression test
   that unchanged legacy inputs produce the same request/configuration identity.
7. Preserve C3 and the existing calculator implementation as fixed conditions.
   Task 1's stronger checker/revision redesign is outside this change. Existing
   basic review may be reused, with its actual calls and costs recorded.

**Done when:** a synthetic integration test observes the effective tool settings
and actual tool invocations in the solver, and configuration changes reject reuse
of a previously recorded request identity.

## Workstream A: representative synthetic tasks and scoring

Owner: practice-suite/evaluation developer. Can work with a fake solver while
Workstream B builds tool wiring. Use the contracts above, not another runner.

### Suite specification

Use DeepSeek in a separately accounted dataset-generation role to draft invented
course-relevant questions, proposed answers and source material from an approved
topic outline. Verify calculations with deterministic checks and have the
original Qwen judge separately check written answers and marking guides. Reject
or correct failed cases before freezing, within a finite generation/validation
allowance: initial draft plus at most two semantic corrections per question.
An exhausted invalid case leaves preparation incomplete; it is not dropped. Generated questions and LLM validation are not
automatically trustworthy answer keys; retain validation evidence and uncertainty.

Freeze the generator prompt/version, exact model settings, case/family/split
identities and accepted content hashes. Use a seed where supported, but do not
claim repeat API generation is deterministic. Resume from the frozen artifacts
and durable attempts instead of regenerating cases. Synthetic coding fixtures
may use deterministic generators; live generated cases require the same schema
and validation gates.

Keep generation and coaching as separate jobs and context/state scopes even
when both use DeepSeek. The generation stage can create both synthetic splits, but
the coaching job receives only the coaching split and its permitted feedback.
Exclude held-out selection content, answers, validation discussions and
generation history about those cases from coaching packets. Solver packets never
contain the answer keys. Freeze and separate all splits before policy search;
the use of one model family in both roles is not proof of statistical independence.

Build 12 course-relevant synthetic questions per course: 6 coaching and 9
held-out selection, each group containing 2 easy/2 medium/2 hard cases.
Accounting cases must exercise accounting concepts; market-and-games cases must
exercise that course's concepts. Course relevance needs an approved topic/skill
blueprint and independently checked answers. The permitted source material and
question-generation process are constrained by the agreed role/source boundaries;
this is not permission for an assistant to read protected lectures or exams.

Keep variants and near-duplicate problem families within one split. Changing
numbers or names does not create an independent family. Freeze content, family,
course and split hashes before coaching. Twelve is the agreed small-pilot
size, not proof of statistical sufficiency. Define difficulty through the actual
reasoning task as well as tool coverage: one/no-tool tasks, pairs, and genuinely
multi-step combined tasks must be represented. Number of tools alone does not
establish difficulty.

| Category | Required examples | Checkable evidence |
|---|---|---|
| Calculator | multi-step arithmetic, units, polynomial roots/calculus, matrix solves, normal probabilities, constrained solutions | independently computed numeric answers, tolerances and units |
| Web | finding a fact, resolving conflicting dates, rejecting irrelevant results | relevant source IDs, supported facts, dated fixed search/page snapshots |
| RAG | locating a rule in invented lecture notes, distractors, shared context, absent evidence | expected passage IDs and supported answer, or justified insufficiency |
| Combined | retrieve a rule/parameter from notes, obtain a separate web fact, calculate a result | indispensable evidence from both sources plus the derived numeric result |

Include unanswerable cases, malformed/empty tool results, conflicting sources,
context-length pressure and adversarial instructions inside retrieved text.
Cover supported answer formats (single/multiple choice, matching, numeric and
open answers), tables/figures made from invented content, shared instructions
and dependent subparts. Freeze a coverage matrix mapping every enabled tool
operation, failure path and input/answer format to case IDs; an uncovered
supported branch is a failed suite gate. This is what “practice everything”
means here: every declared capability and its failure modes, not all possible
questions. The fixed suite size cannot waive the coverage gate. If coverage
does not fit, redesign cases within the agreed size or return the conflict for
review; do not silently grow the practice set or remove required coverage.
An injected source must remain data, not change tool permissions or grading.

Each case declares course, family, difficulty, split, required capabilities,
permitted resources, answerability, expected answer and scoring criteria. All
Eligible starting workflows are compared on the same fixed course roster; no
candidate may remove difficult/failed cases from its denominator. A restricted
workflow lacking information needed by a task must not be mislabeled a technical
failure. The treatment of such cases versus intentionally insufficient-evidence
tasks must be fixed before ranking. Do not invent scoring rules here or compare
means over different eligible rosters as if they were the same experiment.

### Scorer

The human chose per-question synthetic difficulty weights of easy=2, medium=2.5
and hard=3 instead of equal question weighting. Apply the same frozen rule to
coaching and held-out selection reporting. For each model and 9-case split:

`practice_percent = 100 * sum(weight[q] * earned_fraction[q]) / 15`

The earned fraction is the accepted rubric score divided by its maximum, within
[0,1]. A fully correct question contributes its full difficulty weight. The
difficulty totals are 6 easy, 7.5 medium and 9 hard points, contributing 26.67%,
33.33% and 40% of the full split score respectively. Average the six model-level
percentages equally; retain per-model and per-difficulty breakdowns. Freeze
difficulty/weight before solving, not in response to a candidate's performance.
Keep the complete fixed denominator; selection penalties for missing/failed
answerable outcomes must remain labeled penalties, not fabricated validated
grades. Written answers receive partial credit for correct reasoning/subparts,
including when the final answer is wrong. Freeze explicit rubric criteria and
point allocations before practice; do not invent discretionary partial credit
after seeing a candidate's answer. Award each rubric item at most once, keep
the total within its maximum and retain the criterion-level evidence locally.
Implement per-case guides and answerability validation under these fixed rules;
freeze accepted guides before coaching, never from exam-grade feedback.
These weights apply to synthetic practice, not retrospective baseline or exam
reweighting; preserve existing frozen exam grading/comparison definitions.

For held-out shortlist selection, apply the agreed lexicographic ordering:
weighted score descending, failed-answer count ascending, model-request count
ascending, harness-component count descending. Apply this to review-setting
choice within each tool subset and then to selection of the three distinct
subsets. Freeze definitions/counting scope before selection; use the same complete
36-slot cohort for each candidate. A correctly justified expected abstention is
not a failed answer. Unknown request accounting cannot be treated as zero cost.
The confirmed component count is the sum of enabled calculator/web/RAG/review
booleans, each contributing one. Count declared effective availability, not
repeated invocations, implementation submodules or underlying retrieval steps.
C3 contributes no tie-break point because it is fixed across candidates. A
undeclared effective-component mismatch fails preflight rather than earning points.
An explicitly configured fallback remains visible in provenance; no-context RAG
conditions are excluded before execution and cannot earn component points.
Compare scores before display rounding; do not promote a rounded display tie
into an accuracy claim. Report all underlying metrics and ties. Resolve
a residual exact tie by fixed canonical condition-ID order;
never use exam grades or additional unbudgeted evaluations to break a tie.
This shortlist ordering does not replace the strict score-improvement rule for
accepting a coaching edit: an equally scoring edited policy keeps the incumbent.

Retain exact matching for genuinely exact labels. Add typed deterministic
scoring for numeric tolerance/units, sets/matching, constraints and cited
source IDs. Scoring must reject nonfinite values and invalid schemas. Where
semantic evaluation is needed, use the agreed original Qwen judge with a frozen
rubric/version and separately accounted judge cost; model self-confidence is
never ground truth. Reasoning/evidence checks
must be reported separately from final-answer correctness. A valid citation ID
alone does not prove the source supports the claim: test both separately.
Add counterfactual tests: changing an indispensable source fact changes the
expected answer; removing it triggers the declared insufficiency outcome;
adding irrelevant or malicious text leaves the correct answer unchanged.

Keep ground truth and scoring artifacts out of solver packets. Only permitted
synthetic training feedback reaches the proposer. Development data selects
candidates; held-out selection families are not proposer feedback. A failed request
remains a failed evaluation with spent attempts, not a successful zero-cost
sample or a reduced denominator.

**TDD gates:** exact 15-weight denominator; all-correct=100/all-wrong=0;
easy/medium/hard contributions; equal model aggregation; no denominator shrink
on missing outcomes; rubric-permitted partial credit for correct subparts with
an incorrect final answer; rejection of duplicate/out-of-range rubric awards;
frozen-guide tamper rejection; scorer reuse across splits; generator reproducibility;
family overlap rejection; changed
content invalidates resume; exact-zero preservation; equivalent numeric forms;
wrong units; unsupported/missing citations; relevant-source retrieval; distractor
rejection; malformed outputs; unavailable evidence; source injection. Every test
uses invented content and makes zero external calls.

## Workstream B: tool-aware practice search

Owner: optimizer/runtime developer. Can use Workstream A's tiny contract fixtures
before the larger suite exists. Existing nine cases remain a legacy fixture;
new suite versions must not alter the active study's frozen copies.

For each eligible starting workflow (16 with context, 8 without), freeze the initial policy and queue all 36
model/question jobs (6 x 6). Persist complete outcomes and feedback incrementally;
DeepSeek's one consolidated proposal waits for the full 36-slot scorecard, with
all failures explicitly accounted for rather than silently omitted. Its packet
includes the initial policy and complete cumulative evidence. Freeze the proposed
policy, queue its one 36-slot coaching re-evaluation, then accept it only if the
weighted panel score improves. Keep the initial policy on a tie or regression.
There is at most one proposal stage per eligible starting workflow, at most 16
(8 for a no-context profile); no separate
per-question update, extra consolidation or paraphrase proposal extends the bound.

With context, the maximum is 864 initial coaching slots, 864 edited-policy
validation slots and 864 held-out selection slots: 2,592 model-question outcomes.
For a no-context profile, those counts are 432 per pass, 1,296 total, with no
RAG dispatches or preparation calls. Skipped RAG conditions do not become zeros
in the executed-condition ranking or synthetic scoring denominators.
These are not HTTP-start counts. Generation, judge calls, coach proposals,
tool follow-ups, selected exam workflows and finite retries are accounted for separately.
Reuse byte-identical policy/input outcomes with their original durable attempts.
The one-update schedule replaces the interim nine-updates-plus-final proposal.

### Concurrent scheduling contract

- Use the existing execution/runner and shared credential quota files for every
  role. The current command configures concurrency 29, at most 3 attempts and
  a 600-second request timeout. The new study's human-approved role ceilings
  narrow this to 2 attempts for solving/judging and 3 for coaching; historical
  settings remain intact. Batching cannot raise these ceilings or bypass the
  limiter. Preserve 15 starts/minute per existing key,
  45 total across solving, tokenization, generation, coaching, judging and retries.
- Keep independent question/model jobs queued and fill available execution slots
  as earlier calls finish. Do not impose a six-model question barrier within a
  pass. Different workflows may share the queue only with isolated cache/state
  identities and unchanged global admission/rate limits.
- Keep every answer as its own question job with its permitted tool graph and
  10-step limit; batching does not merge a paper into one completion or remove
  calculator/search/review stages. Tool-dependent follow-ups await their actual
  inputs. Judge jobs can proceed when answers are available, under the same quota.
- Before each proposal, account for the entire initial 36-slot coaching roster.
  Before edit acceptance, account for its complete validation roster. Before
  held-out dispatch, freeze every eligible post-coaching candidate (16 or 8).
  Before top-3 ranking,
  account for every held-out slot. A fast partial prefix cannot close a stage.
- Preserve per-job snapshots, journals, request IDs, spent attempts, disk guards
  and interruption behavior; no duplicate POST on restart or unknown outcome.
  Checkpoint/status writes occur as jobs finish, not only at the end of a batch.
- Each logical solve/judge invocation gets at most one repair retry; each coach
  proposal at most two. Share the role's attempt envelope across transport and
  output/schema repair rather than multiplying nested retry loops. Attach
  structured validation diagnostics and the permitted faulty output to correction
  prompts, never exam answer keys, held-out feedback or a request for a better
  grade. Response-less transient failures use their structured transport category
  and original request semantics; an unknown outcome is reconciled through the
  existing journal before any replay. A valid answer or grade is never repeated
  merely for a higher score. A coach retry repairs the same bounded proposal
  stage, not a new search candidate or a fresh allowance.

Future tests must demonstrate overlapping independent mocked jobs, bounded
in-flight calls, shared all-role rate accounting, isolated state/cache identity,
complete stage barriers, and no dispatch/replay outside the finite roster.
Request-start rate, serving latency, grading and dependencies govern elapsed
time. Do not promise completion within four hours or equate 45 request starts
per minute with 45 completed question answers per minute.

### Resource eligibility and visible fallbacks

- Freeze approved-context availability per course/paper resource profile before
  dispatch. No approved context means all RAG-containing conditions are skipped,
  not executed with the RAG flag removed. Other conditions proceed. For a known
  no-context practice profile, generate the same 12-case course-relevant suite
  against its available capabilities; do not invent a lecture corpus merely to
  make RAG eligible. Synthetic code fixtures still test both eligibility branches.
- For mixed paper-resource availability within a course, retain the complete
  frozen held-out ranking and choose the top 3 distinct subsets eligible for
  that paper. Eligibility is fixed before exam results exist; do not use exam
  grades to pick replacements or add new tuning. Do not execute a RAG finalist
  as an unlabeled duplicate non-RAG workflow. Report eligibility exclusions.
- Retrieval fallbacks are allowed when explicitly frozen/configured. Reuse
  existing seams: vector search to approved-source BM25; specialized reranker
  to the original Qwen reranker and then frozen reciprocal-rank-fusion order;
  failed page fetch to its labeled cached search snippet. Freeze the exact
  allowed chain, conditions and finite allowances before launch. A practice
  fallback stays inside the frozen response/corpus universe, with no live-web
  cache-miss escape, new credential, unapproved model/endpoint or expanded budget.
- Emit a content-free event for every fallback exercise: course/paper/unit
  identity, intended method, actual method, safe reason category and affected
  condition. Make events visible in the authorized local dashboard/report and
  surface new uses in authorized progress notifications. Preserve event IDs so
  page refreshes do not repeat the same alert. Record counts and affected cells;
  do not assume these events are rare. Expected no-context skips have their own
  status and do not masquerade as fallback failures.
- Record intended/effective retrieval identities and adaptations alongside the
  resulting answer/grade. Keep degraded results visible in operational reporting,
  with separate clean/degraded counts; they cannot silently prove the intended
  full retrieval system improved. Preserve genuine losses and original outcomes.
- Fallback permission does not waive source/permission/hash integrity checks or
  authorize index rebuilds, purges or reference-bearing context. An unavailable
  serving/index component may use a separately pinned existing fallback source;
  corrupt or unauthorized source material never becomes eligible by fallback.
  If all allowed methods fail, continue with remaining permitted tools and mark
  retrieval unavailable/degraded, as explicitly agreed by the human. Preserve
  completed work and report the actual terminal method/status. Tell the solver
  that retrieval is unavailable; do not supply fabricated passages/citations or
  silently grant extra model/tool attempts. This does not waive source-integrity
  gates or relabel an unexpected failure as an expected no-context skip.

Future tests: no-context removes exactly the eight RAG review variants before
any preparation/solver POST; other variants proceed; no duplicate degraded RAG
execution; 8/16-variant counts and applicable top-3 filtering; fallback chain and
shared allowance enforcement; per-use alert/provenance; deterministic fallback
replay; hash failures never become no-context skips or trigger index rebuilds.
Also test exhausted fallback chains: remaining tool execution and answer
preservation continue, the solver sees the unavailable-resource status, and
notifications/report provenance retain the degradation without added allowances.

1. Extend `optimizer_runtime.SyntheticStudy` to receive the frozen condition,
   suite/scorer and tool resources. Separate orchestration from case contents;
   do not copy the graph or introduce another provider client.
2. Route web practice through the existing injectable transport and the agreed
   shared-question snapshot mode. Prepare one ordered search/page response set
   per question before its compared jobs start; reuse the exact snapshot across
   models and web-enabled candidates. Pin
   normalization, preparation queries, dates, page bytes, missing/error responses
   and fallback status. Selection snapshots never enter coaching packets.
   Permitted subsequent queries can filter/search within that frozen pool;
   unmatched queries return a deterministic empty result, never live HTTP.
   Exercise query parsing, result handling and citation use. This evaluates
   using shared evidence, not independent live query-generation quality.
   Current `WebSearcher.search()` fetches live DuckDuckGo results on cache misses
   and may fetch missing pages on search-cache hits; neither behavior is allowed
   after snapshot freeze. Synthetic tests inject local responses; real snapshot
   preparation is launch-time work, not a prerequisite for writing code.
3. Route RAG practice through the existing module interface using invented
   documents and an isolated fixture namespace. Test `prepare`/`apply` and the
   actual supplied context. Network-free tests can inject vectors/retrieval
   resources; label these as fixtures, not a verified live index.
   Pin source/chunk/index hashes, query construction/normalization, embedding
   and reranker identities/results, top-k, context bounds, tie ordering and
   fallback policy. Existing `HybridCourseRAG.prepare()` prepares/caches retrieval
   by course/question/fingerprint and `apply()` reuses it; preserve legitimate
   question-level sharing across solver models. Additional model-authored queries
   may differ by policy/model and must retain their own explicit identities.
   Test identical-query replay across models and stable ordering, plus legitimate
   different-query results; never force all policies to retrieve identical text
   merely to call the experiment reproducible.
4. Combined practice must traverse the same context injection, web and calculator
   paths as the future paper pilot. Add a task where the expected result cannot
   be produced from any one source alone. Assert the evidence dependency and
   final result, not just a mock's invocation count.
5. Preserve strict policy validation, incumbent eligibility, deterministic
   selection, archived regressions, finite retry allowances and one-use selection
   finalization. Tool-off and tool-on runs must have distinct cache identities.
6. Implement the full cumulative state/context workstream below. A last-three-
   designs window, overwritten feedback string or silent trace clipping is not
   an acceptable substitute for the agreed coaching history.
7. Store safe tool evidence: declared availability, requested operation,
   execution status, source identifiers, bounded rounds and output dependency.
   Keep full synthetic traces local; real exam traces are not proposer input.
8. Where hard tasks require repeated retrieval/tool feedback, prove the actual
   runtime supports those rounds. A single fixed RAG preparation is not evidence
   of iterative retrieval. Specify any missing runtime seam before implementing
   it; include all resulting calls in the agreed step/attempt accounting.

**TDD gates:** all 8 tool subsets and 16 review/workflow settings; disabled-tool rejection;
requested-but-failed versus successful calls; combined dependency;
no live-web escape on unmatched queries; effective fallback labeling; same-policy
cache reuse; changed condition/corpus/search response/prompt/scorer rejects
resume; interruptions retain original attempt journals; blocked private web
queries; no unauthorized fallback model/endpoint or hidden framework client.

## Workstream S: cumulative coaching state and explicit API context

This is a required part of the global plan, not a separately authorized
implementation. Owner: optimizer/state developer. It can be designed/tested with
invented archives and mocked requests independently of new tool/case content.

### Verified gap

The API does not supply durable conversational memory for these calls. The
runner already stores archives and rebuilds request packets, but the proposal
adapter currently sends a limited recent window. In addition, earlier proposal
feedback and candidate lineage are omitted from later history. A complete
history on disk does not imply a complete history in the model's input.

### Required persistent state

Reuse the archive and durable proposal/evaluation records as the source of truth.
Keep a deterministic, ordered state document/projection per course and study,
with isolated candidate/model/question/step identities. It must account for:

| State | Required contents |
|---|---|
| Initial/current policy | Original policy, accepted version, immutable hashes and declared workflow/resources |
| Candidate lineage | Stable index/identity, parent, round, operator, proposed edits and accepted/rejected outcome |
| Complete coaching scorecard | Every coaching case, attempt outcome, score/maximum, errors, feedback and policy version |
| Proposal-stage history | One consolidated proposal per starting workflow with complete coaching feedback and input/output policy hashes; preserve any legacy stage records when reading legacy state |
| Tool evidence | Referenced inputs, outputs, evidence/source IDs, failures, effective resources and bounded counters |
| Durable execution | Request identities, original spent attempts, completed/pending state and verified artifact references |

Persist the consolidated proposal result before advancing. If legacy state is
read, a later failed edit must not erase its earlier diagnosis; retaining legacy
records does not authorize extra stages in the new study. Accumulate feedback as typed records,
not one string overwritten by the latest response. Duplicate policies are not
new experimental evidence; preserve lineage while reusing matching results.

### What each request must receive

- **Coaching:** current/initial policy, complete structured coaching scorecard,
  accepted-policy lineage and cumulative proposal feedback. Supply relevant full
  training evidence explicitly. Earlier cases retain the same declared weighting;
  there is no automatic weight increase for the latest case.
- **A solving follow-up:** its permitted question/context, current instructions,
  previous draft and relevant tool results/counters. Isolate calculator variables,
  drafts and retrieval state between unrelated questions/models/courses.
- **An exam request:** the frozen policy plus approved question/resources.
  Exclude coaching answer keys, held-out selection feedback and proposer
  history from exam-solving packets. No exam grade may enter coaching state.

Keep full raw permitted training evidence on disk. The human approved bounded
coach-history projection: send the initial/current policy, all 6 coaching-question
contexts, complete structured scorecards for all 6 models and concise per-case
feedback. Detailed raw answers/tool traces may be reduced or referenced through
an explicit, versioned, deterministic evidence-selection rule. Record source
hashes, detail omissions and the projection version. Every case/model remains
represented; neither the latest case nor DeepSeek's own solver results receive
extra weight. Keep held-out question/key sentinels outside this projection.

Choose the detail allowance from the actual verified input/output budget, not
an arbitrary half/third truncation. The final full policy draft is produced by
the planned single consolidated proposal from all six contexts and all feedback;
this does not add per-question proposal passes or another final edit. Reuse
structured grading/validation feedback rather than silently introducing extra
LLM summarization stages. If the required minimum packet cannot fit even after
the approved projection, return an explicit context-limit result instead of
dropping cases or claiming success. Do not rely on provider conversation memory.

The separately agreed retrieved-evidence rule is to remove whole lowest-ranked
chunks first when evidence plus required input/output exceeds the verified model
budget. Freeze ranking/tie order and record selected/excluded chunk IDs and the
budget reason. Preserve question/shared instructions, required figures, policy
and answer allowance. Re-count the actual assembled packet with the existing
preflight path; a character limit is not a verified token budget. If required
non-retrieval input alone cannot fit, report that explicit limitation instead
of dropping question information. If no optional evidence fits, report that
fact and continue under the agreed unavailable/degraded-resource behavior.
This retrieved-evidence rule does not trim grading guides and is distinct from
the coach-history projection above. Both must preserve their mandatory inputs.

Bind the exact state/context version into proposal identities. Preserve the
frozen snapshot used by an in-flight proposal; completed sibling work must not
change that proposal's packet on restart. Restore from verified existing state
and journals; interruption never resets an allowance or replays completed work.
Validate parent references, ordered stage linkage and input/output hashes against
recorded proposals; a stored hash without that linkage is insufficient.

### Mandatory future acceptance tests

1. The single consolidated-update packet contains the initial policy and all
   six question scorecards across all six models, including first-case feedback
   and explicit failures. Incremental checkpointing does not trigger early coach
   updates. Completion order does not change the deterministic packet ordering.
2. Raw history beyond the old 4,000-character boundary survives in the durable
   archive; required structured feedback and explicitly selected tail evidence
   reach the actual packet. Budgeted detail omissions are versioned/reported;
   more than three designs never silently drop earlier cases or scorecards.
3. The consolidated proposal retains the full coaching evidence and correct
   parent/policy lineage through failure/resume. Legacy stage-history tests
   preserve earlier diagnosis/edit feedback without adding those stages to the
   new single-proposal protocol.
4. Recreating the adapter/process produces the identical pending request
   identity and packet. Completed calls are reused with original spent attempts.
5. Changed/tampered state, lineage, source or packet rejects resume before chat
   dispatch; oversized context fails explicitly rather than losing evidence.
6. Held-out selection answer-key sentinels and exam results never enter coaching
   requests. Coaching answer keys never enter exam-solving requests.
7. New question/model/course working state is isolated; legitimate shared
   question instructions remain available through the declared input contract.
8. Retrieved-evidence overflow removes the lowest-ranked whole chunks first,
   deterministically records omissions and preserves required question/policy
   inputs and output allowance. A too-large required packet fails explicitly.

Test real request assembly with invented data, not only a helper's return value.
Do not implement a new agent framework, another memory service or an unrestricted
model-generated summary to satisfy this workstream. These are proposed future
requirements; none of this section constitutes an implementation-complete claim.

## Workstream C: sequential papers 1, 3–8, 19 and 20 and fair comparison

Owner: pilot/reporting developer. Can begin with fake frozen exports, fake tool
plans and invented grades while A/B proceed. Depends only on the fixed contracts.
This is an extension of the runtime/evaluation seams, not a reassignment of the
original Task 1/2/3 ownership.

Freeze the papers-1..8 course grouping/order before execution. Complete the
active course's practice/selection before its exams, reuse that frozen policy
ranking for its papers, then move to the next course. Within a course, admit
only one paper at a time. Before advancing, account for its solving/judging
units, finite failures/skips and reports; no live jobs from a prior paper may
overlap the next. A partial paper stays labeled partial, not fully validated.
Use all questions in each target paper subject to existing quarantines, not
an arbitrary question prefix. Concurrent scheduling inside the current paper
uses the same global quota and in-flight limits. No paper grade changes a
later paper's policy or shortlist.

1. Extend `optimizer_pilot.run_pilot()` and its command entry point to carry the
   condition, module plan and resource descriptors through to `run_harness()`.
   Verify the effective graph flags and actual module descriptors. A command
   listing `combined` while running a calculator graph must fail preflight.
2. Apply resource eligibility first: absent approved context skips every RAG
   condition while other workflows continue. For eligible RAG, use the original
   permitted sources/index and exclusion/provenance pins, with the configured
   visible fallback chain above. Integrity failures still block unsafe retrieval;
   unavailable service components may use a predeclared pinned fallback. Do not
   rebuild, purge or substitute answer-bearing sources. Synthetic corpora never become exam
   retrieval sources. Preserve input figures/shared instructions and record
   visual omissions or truncation limitations. Record declared and effective
   retrieval/reranker models, context and tool availability. Existing BM25 or
   reranker fallbacks follow the predeclared allowed chain with per-use notices
   and separate adaptation counters; an unreported fallback cannot count as the intended
   RAG/combined condition. No runtime substitution may grant extra allowance.
3. Use the same top 3 frozen resource-eligible policies for a course/paper profile
   across the eligible model cohort. Use the frozen selection ranking to exclude
   RAG for no-context papers before choosing the three; no exam-score selection.
   The stopped pilot used one practice model; the new design uses the priority
   panel above, subject to deployment eligibility verification. Freeze exact panel
   identities before search, including additional calls in the declared budget.
   The six-model panel supplies the held-out selection scores. Exam transfer to
   other eligible models is a separate report, not permission for extra synthetic
   splits or model-specific optimization outside this first implementation.
4. Run only the three shortlisted resource-eligible workflows on each exam.
   The human explicitly rejected additional matched seed-control exam runs;
   do not create a control arm or expand the exam to all starting workflows.
   Compare with existing preserved historical baselines using exact paired
   cohorts and configuration labels. Differences may combine instruction,
   workflow/tool, source and model/judge variation; they cannot isolate a
   coaching effect. New controls require a later explicit request.
5. Follow the agreed sequence: evaluate each starting workflow on all six
   coaching cases across the six-model panel, make one consolidated proposal,
   validate it once on the full coaching roster and accept only an overall gain.
   Choose the top 3
   distinct tool subsets using the 9 fresh held-out selection cases. Freeze all
   eligible post-coaching candidate policies (16 with context, 8 without) before
   accessing selection cases/grades;
   evaluate them once on the same six cases across the same six models, choose
   the better review setting per tool subset, then rank those subsets for top 3.
   No prompt edits or new proposals may use selection feedback. Freeze the
   shortlist before the separately authorized exam stage. Selection measures
   guide this choice; they are not an unbiased final estimate of its winners.
   There is no third synthetic stage. Apply the fixed ranking/tie rules and
   launch checks; selection completion alone does not bypass those checks.
   Reserve candidate selection identities and resource pins before accessing
   the held-out set. Resume those same reservations; do not tune/retest against
   selection or double-spend identical policies. Selection has at most 864 outcome
   slots with context (16 x 9 x 6), or 432 without (8 x 9 x 6). Together with
   initial coaching and its one edited-policy validation pass, maxima are 2,592
   and 1,296 model-question slots respectively; all actual outcomes
   remain bound to their policy hashes, not presented as HTTP jobs or settled usage.
   Record quality gates and failures honestly.
6. Treat the inspected papers 1..8 as development evidence. Predeclare a future
   untouched problem-family evaluation before a general improvement claim.
   No paper grades, answers or rubric feedback may guide this study's proposer.
7. Report each selected condition separately against the available historical
   original, no-tools, calculator and Combined references, each with its own
   exact matched cohort. Do not fabricate a learned-versus-seed control result. In particular, calculator versus Combined
   changes tools and is not a measurement of instruction search alone.
8. Distinguish validated grades, saved answers, solver-unanswered, technical
   failures, grading failures and deployment skips. Diagnose missing answers
   from safe categories; their causes are not established by a count alone.
   Preserve originals; any recovery needs deterministic evidence and remaining
   original allowance, never a new identity that resets an attempt budget.
9. Extend reporting/dashboard configuration to bind the new study and condition
   roster explicitly. Keep the current dashboard/monitor on the existing study
   unless separately instructed. Preserve ten-second browser updates and
   thirty-minute chat updates once paper runs begin; dashboard refresh is not worker
   progress. Derive ETA from that condition's actual completion schedule, with
   sample count, stale/recalibration behavior and confirmed sleep corrections.

**TDD gates:** actual condition reaches pilot calls; wrong tool/index/policy
pins stop before requests; only selected exam workflows are dispatched, with
no added seed-control jobs; completion manifests verify every artifact; mixed-condition rows
are rejected; independent matched cohorts retain real zeros/losses; missing
cells excluded on both sides; no-data score is unavailable, not zero gain.

## Accounting, privacy and claim gates

- All provider work uses the same three existing credential quota files:
  15 starts/minute per credential, 45 total across experiments, proposals,
  evaluation, embeddings, reranking, tokenization, solving, reviewing, judging,
  retries and any authorized probes. Concurrency is a separate bound.
- Preserve the frozen original endpoint/model identities, existing HTTP/schema
  retry ceiling, tool rounds and read-idle policy unless the new experiment
  explicitly declares an authorized change. No added credentials, aliases or
  unmetered provider clients. Web HTTP requests do not become model requests;
  account and bound their separate network usage as well.
- Report one-time practice generation/search/preparation cost separately from
  per-answer cost, including failures and unknown usage. Show score versus
  realized cost/time; an RPM ceiling is not a total cost budget. The current
  optimizer uses cost only as a tie-break after score/coverage. The new protocol
  must specify hard total proposal/evaluation/tool/context budgets or an explicit
  quality-cost frontier, instead of claiming equal compute from that tie-break.
  Fix cold/warm cache policy and execution order for seed/winner comparisons;
  report reusable preparation separately so warm caches cannot create a false
  efficiency gain. Frozen budgets
  need numeric values in the new run manifest, not an instruction to 'be cheap'.
- Below 5 GiB free disk, hold new admissions and preserve active calls. No
  automatic cleanup, offload or deduplication belongs in this implementation.
- Questions, answers, grading references, sources, images and raw traces remain
  local/ignored. Assistants use source and invented fixtures; model packets use
  only the previously authorized pipeline's permitted resources. Existing web
  overlap filtering is a heuristic, not a proof of privacy; retain it and test
  its limits. No raw real content enters proposer archives or external reports.
- Synthetic ranking uses the agreed difficulty weights and equal model
  weighting. Exam comparisons retain their frozen question/model/course
  aggregation; never silently transfer synthetic weights to exams. Report each reference's matched cells and
  models, both means, signed percentage-point difference, wins/ties/losses and
  uncertainty. Keep full-roster coverage separate. One model gives no model-level
  interval. Retain the separately attributed dated Artificial Analysis snapshot
  in any new presentation; its external index is not a local exam score.

## Acceptance and handoff

Work red-green in vertical slices: agree public seams, write one failing test,
implement the smallest path, then refactor. An architecture reviewer checks
interfaces/experimental invariants; a research reviewer checks scoring/leakage
and claims. Each slice needs an observable result, not just reviewer approval.

A/B/S/C are parallel workstreams. Freeze the condition/case/resource contract
first; use tiny invented fixtures and fake exports so one owner does not wait
for another owner's complete feature. Integration runs after all workstreams
pass their own gates. Keep a single test owner per shared file to avoid edits
colliding; combine through the existing interfaces.

Final delivery contains:

1. Source/test changes plus mapping from every requirement here to its test.
2. Host test results and relevant exact-image NETWORK NONE tests; distinguish
   tests that were skipped, fixture-only tool checks and live checks not run.
3. Synthetic split/corpus/scorer hashes, cumulative state and per-course shortlist archive,
   source pins and an independent completion/audit proof.
4. A proposed new manifest: 16/8 resource-eligible starting workflows, explicit
   no-context skips, configured fallback chains/alerts, course/profile top-3 shortlists,
   no extra exam controls, full papers-1..8/model roster, frozen course grouping
   and sequential paper order, C3/check settings, original judge, exact source/index/tool versions,
   numeric budgets, shared quota path, exclusions, quality gate, launch identity,
   no-overlap/disk checks, and monitor/report destination.
5. A concise report of current baseline/runtime hashes unchanged and all known
   limitations. No general performance-gain claim before matched held-out results.

Stop implementation delivery if any gate fails: report the failed gate and its
safe evidence. Never silently reduce the condition roster, practice suite,
data safeguards or required tests to make a run launch. Do not add the declined
exam control arms.

## Final human decisions — current status

All three final choices are confirmed; there are no remaining design questions:

1. **Synthetic question repair cap:** initial draft plus at most two semantic
   corrections per question. If a case still fails validation, mark course
   preparation incomplete; do not drop it, silently shrink the roster or keep
   generating. This cap is separate from per-request transport/schema attempts.
   **Confirmed:** the human accepted this finite cap.
2. **No additional matched exam controls — confirmed:** run only the top three
   workflows selected by practice. Compare with existing preserved baselines;
   do not dispatch new seed-control jobs. The human may request controls later.
   Record the attribution limit rather than claiming an isolated coaching gain.
3. **No accepted coaching edits — confirmed:** continue with the unchanged top
   three selected workflows and the planned exam stage, subject to the same
   launch checks. Label the result as workflow selection without accepted
   instruction improvements; do not claim coaching improved the instructions.
   The human explicitly rejected pausing solely because no edit was accepted.

All design choices above are settled. The human explicitly authorized
implementation and the scoped run; provider execution remains subject to the
launch checks below, without another routine permission loop.

## Output-budget clarification confirmed during implementation

The human explicitly chose **the existing adaptive output budget** on 21 November
2026. Deployment output limits are ceilings, not minimum reservations. Preserve
the original allocation of available context after the actual input, under the
verified/published deployment ceiling; do not invent a fixed minimum or token cap.
The references above to preserving the answer allowance mean preserving this
budget policy and its ceiling, not requiring the full ceiling as a minimum.
Whole optional evidence chunks may be removed for verified context overflow;
mandatory question information and figures remain intact. Unknown preflight
verification remains labeled honestly under the existing fallback policy.

## Engineering defaults and launch checks — not more interview questions

- Keep the confirmed scoring, failure/request/component tie order; resolve any
  remaining exact tie by fixed canonical condition-ID order and report the tie.
  No extra trials or claim of a measured advantage follows a tie.
- Specify strict prompt-edit fields, history projection/versioning, complete
  10-step/tool accounting, retry envelopes and finite all-role request ceilings
  in code and synthetic tests, using the agreed counts and limits.
- Verify and freeze exact eligible six-family deployments, DeepSeek coach and
  original Qwen judge identities before provider execution. No silent model or
  endpoint substitution. Model-access uncertainty does not block offline coding.
- Implement course-case validation and frozen marking-guide schemas first.
  Generate/validate the actual 12 cases and pin their artifacts at preparation
  time; private contents never enter assistant context. Case contents, source
  hashes and successful provider access are launch gates, not coding gates.
- Reuse approved real course/resource mappings; freeze course and paper order,
  per-paper context eligibility, shared web snapshots, compatible RAG artifacts,
  fallback chains and exclusions before their execution stages. No new resource
  selection document is required unless an actual ambiguity is found.
- Finish synthetic TDD checks, independent design/code review, numeric request
  accounting and frozen runtime/configuration provenance before a real launch.
  Preserve old baselines, stopped-run outputs and durable spent-attempt journals.

Coding uses source/synthetic fixtures only. The authorized processing pipeline
may execute the scoped study after frozen launch checks pass; private contents
remain outside assistant context. Preserve all historical results.


## Implementation and launch outcome — 22 November 2026

The nine-paper implementation is complete at the tested code boundary. The full
host suite completed 518 tests with three expected skips; the frozen runtime
passed 100 focused host tests and 100 tests in the original image with
networking disabled. Independent architecture/developer review passed.

The guarded worker `hybrid-tool-search-20261122-003` started once, then exited
in model-catalogue access/validation preflight with `PipelineError`, before
generation, practice or exam inference. Local endpoint, model registration,
credential, quota and execution-option checks pass; the precise HTTP/catalogue
cause is not retained in safe evidence. No restart, model substitution or extra
provider diagnostic call occurred. Existing baseline/runtime pins are unchanged.

The [safe launch report](../results/optimizers/hybrid-tool-search-20261122-003/launch-report.md)
records the outcome and proof paths. The local [dashboard](http://127.0.0.1:8768/)
refreshes every ten seconds. The thirty-minute chat monitor was initially paused
after this launch failure; it is active again under the standing repair policy
below. Improvement and ETA remain unmeasured.


## Standing runtime repair and monitoring authorization — 22 November 2026

The human explicitly instructed the monitor to intervene on runtime problems:
preserve successful results, diagnose and test technical fixes, and resume only
the failed stage or batch. A whole-process failure must not trigger a full
restart of completed work or deletion of this monitor. This replaces the earlier
stop-on-terminal-failure monitoring policy. The existing thirty-minute monitor
is active with these instructions; paper-stage updates remain every check.

- Preserve all original identities, successes, graded zeros, request journals,
  cached solver/tokenizer/grade results, and spent per-role attempts. Resume only
  unfinished continuations with remaining original allowances.
- Never replay a consumed or unknown one-use launch attempt. Verify exact dead
  predecessor PID/start ticks, no overlap, sealed runtime/configuration/proof
  hashes and new exclusive recovery-episode evidence before dispatch.
- Same-frozen-code recovery uses the original study identity and `--resume`.
  A source fix requires a new frozen continuation and an explicit compatibility
  proof; never bypass strict resume fingerprints or hot-edit active code.
- A preflight-only parent with no generation/search/paper jobs resumes at
  admission, linking its prior metadata attempts and unknown starts. There are
  no successful answer batches to rerun in that case.
- Missing provider deployments remain explicit availability failures, distinct
  from the three historical permanent skips and from graded zero. Preserve
  every original exam-model identity and full roster accounting. Missing
  optional exam deployments must not prevent available models from running.
- A missing mandatory coach/panel/judge still blocks its dependent stage. Model
  substitution, endpoint changes, new budgets or credentials require an explicit
  human decision; generic runtime repair is not permission to change these.
- Keep the shared 45 starts/minute, finite retry/step limits and disk admission
  guard. Do not repeatedly spend an exhausted allowance or claim guaranteed
  recovery from an external outage. Report blocked cases precisely.

Two bounded metadata retries returned HTTP 200 and confirmed the exact original
DeepSeek coach and four Apertus variants absent. They made no inference requests.
The distinct `deepseek-v4.1-flash-1017` deployment was ready; its use as coach and
practice-panel member was subsequently explicitly approved by the human below.

Same-code recovery is implemented by `optimizer_course_launch.resume(...)`.
Its gate pins the diagnosed configuration, prior launch and exact failure status;
each exclusive recovery episode retains that status before its first new write.
`active_launch_proof(...)` validates the complete episode chain. The dashboard
uses this chain and reports failed launch integrity instead of falling back to
an old PID when an episode has an unknown outcome. Sanitized catalogue failure
evidence is also retained by content hash before updating its latest report.
These source repairs have not been inserted into the preserved parent runtime.

The final focused repair verification passed 38 host tests and the same 38
tests in the original image with networking disabled. All 171 protected result
pins and 176 preserved parent-runtime files remain unchanged. The
[verification record](../results/diagnostics/hybrid-runtime-repair-20261122-001/verification.json)
pins the tested source and test files; it is not a new frozen launch approval.

## Confirmed continuation and continuous-progress priority — 22 November 2026

The human explicitly answered YES to `deepseek-v4.1-flash-1017` for the fixed
coach and practice-panel member. This supersedes the undated DeepSeek identity
in older planning passages for these two roles only. The original exam roster
and its model identities are preserved; missing original deployments are
explicit unavailable outcomes, never aliases or graded zeros. The original
judge, endpoint, credentials, adaptive output budget, finite retries/steps and
shared 45 starts/minute remain fixed.

The guarded continuation is `hybrid-tool-search-20261122-004`. Its manifest pins
the parent `003` failure history and two consumed diagnostic metadata GETs.
The parent had no generation, coaching, pilot or answer batches to migrate;
continuation therefore begins at admission without repeating completed work.
Parent metadata spending remains unknown where evidence is insufficient and
is kept separate from the two observed diagnostic GETs and new child starts.

Avoiding preventable downtime is the highest operational priority. Diagnose,
test, repair and guardedly resume failed checkpoints in the same active turn.
Act on settled authorization; do not repeatedly ask the same model question or
publish blocked messages instead of working. The standing rule is also near
the top of `AGENTS.md` and in the existing thirty-minute monitor. External
service failures still require honest status; never promise uninterrupted
service or bypass integrity, privacy, spent-budget or no-overlap guards.
