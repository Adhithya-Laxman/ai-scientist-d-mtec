# Hybrid tool-search design session — settled decisions

22 November 2026 practice-size amendment: 12 questions per course, six coaching and six selection, each two easy/two medium/two hard; 36 six-model outcomes per pass. Prior frozen test/run evidence remains attached to its original scope. The reduced continuation must preserve original versions and spending, and pass fresh host/image checks before launch.

21 November 2026. The final choices are settled. The human has now explicitly
authorized implementation and the scoped practice/papers-1,3–8,19,20 run, superseding
the earlier documentation-only hold. Provider execution still requires the
global plan's frozen launch checks. The original Task 2 pilot remains stopped; results and
durable journals are preserved. The existing scientific-calculator trial and
historical baseline remain outside this stop/change scope. No old worker restarts.

Latest scope amendment, 22 November: omit Paper 2; run Papers 1, 3–8, then
19 and 20, exactly in that order (nine papers, 27 selected workflow runs).

## Confirmed choices

- Search may explore instruction edits and tool/workflow choices.
- Compare candidates over a common complete practice roster. Missing answers
  to answerable tasks count against selection; legitimate insufficient-evidence
  tasks need a distinct expected outcome. Preserve technical-failure categories.
- Use 12 invented questions per course: separate coaching and held-out selection
  groups of 6, each containing 2 easy, 2 medium and 2 hard tasks. This replaces
  the earlier 27-case/three-stage proposal. Choose the top 3 using the held-out
  nine, not the coaching scores; there is no third synthetic stage. Selection
  scores are not an independent final estimate of the chosen winners. Problem
  families and close variants stay within a group. These are small pilot sets,
  not evidence of statistical sufficiency.
- Keep the 2 easy/2 medium/2 hard structure per stage fixed and bound the whole
  search, not just individual answers, to preserve time for the exam study.
  The human explicitly reaffirmed this priority. Apply the confirmed proposal,
  evaluation and attempt limits below; no automatic suite expansion or endless
  re-evaluation is approved. After reconsidering per-question updates, the human
  accepted the single consolidated update and full-set re-evaluation below.
- The human rejected the proposed four-hour cutoff. Keep finite passes, question
  steps and retries, without a fixed wall-clock deadline. For a frozen workflow
  pass, queue all 36 independent model/question jobs under the shared limiter
  and existing in-flight bound rather than waiting for each question's six-model
  batch. Keep outcome checkpoints current as jobs finish. Initial coaching plus
  held-out selection has at most 1,152 outcome slots with context; one edited
  coaching pass adds at most 576. A no-context profile halves these counts.
  Forty-five request starts/minute is not forty-five completed answers.
- Exercise resource and workflow hotspots: single/no-tool cases, tool pairs,
  all three tools, and multi-step feedback/tool use. Tool count alone is not a
  validated definition of difficulty; the concrete questions still need review.
- Test all 8 subsets of calculator/web/RAG, each with existing basic review
  off and on: up to 16 starting workflows. Without approved context for a paper,
  exclude every RAG-containing subset entirely; run only `none`, `calc`, `web`,
  `calc+web`, each review off/on (8 starting workflows). Record RAG skips as not
  applicable, not failures/zeros. Other workflows continue. Do not run nominal
  RAG recipes as duplicate non-RAG executions. C3 stays fixed. Each eligible variant sees
  the same coaching questions. These are choices of available tools, not a
  requirement to call every available tool on every question.
- Prepare web results once per question, freeze ordered search results, snippets,
  fetched pages and fallback status, and share the snapshot across all models
  and web-enabled workflows. Further lookups remain inside that frozen question
  pool; no per-model live refresh/cache-miss escape. Non-web workflows receive
  no web evidence. Pin preparation/query versions, keep selection snapshots
  outside coaching. This differs
  from historical dynamic live search; report that difference explicitly.
- Reuse approved real RAG course/document mappings, existing index and compatible
  artifacts without a fresh document-selection or corpus re-index/embedding pass.
  Verify integrity/exclusions; reuse matching question evidence or prepare it
  once from the existing index within budget. Synthetic practice/tests still
  use isolated invented resources, not real private lecture contents.
- Maximum 10 model decision steps per question, including initial solving,
  tool follow-ups and final review; permit earlier completion. Formatting and
  tool-operation accounting must be frozen. Role retries are 1 for solving and
  judging, 2 for the coach (2/2/3 total attempts including initial calls), with
  structured correction feedback. Never retry a valid low score or multiply
  nested transport/schema allowances. These limits apply only to the new study.
- When retrieved passages exceed the verified available context budget, drop
  lowest-ranked whole chunks first. Preserve required question/shared information,
  policy and answer allowance; record evidence omissions and deterministic order.
  This confirmed rule concerns retrieved evidence, not the coach's earlier
  question history. The confirmed coach-history projection is specified below.
- Make one consolidated DeepSeek update per starting workflow after all six
  coaching questions across all six models are accounted for. This is also the
  final consolidation; no extra final/per-question edits follow. The human
  accepted this after reconsidering the interim per-question update schedule.
  Save cumulative feedback incrementally and include the initial policy and
  complete scorecard in the one proposal packet; do not average prompt strings.
- Re-evaluate the proposal once on all six coaching questions across the panel.
  For acceptance, require improved overall
  score and retain the incumbent on a tie. The human accepts individual question
  regressions when the full-set score improves; record every loss. Resource-limit
  violations or answer leakage disqualify the candidate regardless of its score.
- Synthetic questions carry difficulty weights of 2 for easy, 2.5 for medium and
  3 for hard. Normalize each rubric score before weighting; each 9-case split has
  a fixed 15 weighted maximum. Average the 6 models equally. This replaces the
  suggested equal-question weighting; it does not reweight historical baselines
  or actual exams. Implement and validate concrete per-case marking guides and
  answerability rules before freezing the generated suite.
- Award written answers partial credit for correct reasoning or subparts,
  including when the final answer is wrong, using a guide frozen before practice.
  The coach/candidates cannot change the marking guide. Exact per-case criteria
  and allocations still need validation before the suite is frozen.
- The final consolidation uses the initial policy and all coaching feedback.
  It still needs evaluation; being the final edit does not automatically make
  it the winning/frozen policy. With context, at most 16 proposal stages and 2,592 synthetic
  model-question outcome slots per course are allowed (initial coaching, one
  edited coaching pass, selection). Additional roles/HTTP attempts are accounted
  for separately; this count is not an HTTP-start count or elapsed-time forecast.
  A no-context profile has at most 8 proposals and 1,296 synthetic outcome slots.
- Token use may be generous within verified model limits, but loops remain
  bounded. Preserve the shared 45 model-request starts/minute across the same
  three existing credentials; this ceiling does not define a total search budget.

- Use one shared policy across eligible models rather than model-specific
  optimization. The human subsequently requested course-specific practice and
  shortlists, so shared here means across models within a course, not one recipe
  across unrelated courses.
- The practice panel must contain at least 6 models, prioritizing Gemma,
  Apertus, DeepSeek, GLM, Meditron and Qwen and the largest eligible model in each
  family. These six receive integration/practice priority per course after
  implementation approval. This supersedes the suggested three-model panel.
  Exact candidates and availability gates are maintained in the global README.
  The human explicitly approved DeepSeek instead of the removed Kimi deployment
  on 21 November. Eligibility remains unverified; further family replacements,
  endpoint migration or a five-model reduction are not approved.
- Use one fixed DeepSeek coach to propose shared policy changes, with all six
  models evaluating each candidate. Freeze its exact eligible deployment before
  search. Keep coach and solver request/state roles separate; use the full panel
  scorecard to accept changes, not the coach's preference or its own solver score.
  The coach choice is confirmed; a claim that DeepSeek ranks best is not verified
  by this design discussion.
- Synthetic grading uses deterministic checks for exact/numeric answers and
  the existing original Qwen judge with a fixed marking guide for written
  answers. This role and difficulty weights are settled; exact rubrics still need review.
  The larger Qwen solver-panel candidate does not replace the original judge.
- DeepSeek drafts course-specific practice questions and proposed answers from
  an approved topic outline. Automatic checks verify calculations; Qwen checks
  written answers and marking guides separately before freezing. This pipeline
  is agreed in the design, not authorized to execute yet. Held-out exam questions
  and solutions are excluded. Generator and coach jobs have isolated state;
  held-out selection questions, keys and generation/validation history never enter
  the coaching context. Validation uncertainty and finite correction limits
  remain explicit; repeated API generation is not assumed deterministic.
- Practice must reflect the actual course's concepts and tasks: accounting for
  accounting, market-and-games topics for that course, rather than generic toy
  questions unrelated to the subject. Source/answer-key permissions still need
  to be fixed; course relevance is not permission to tune on held-out exams.
- Retain the top 3 combinations instead of exporting only a single global
  winner. The actual exam stage runs only that course's same top 3 frozen
  workflows across all eligible models, with separate outputs/grades per
  workflow. It does not run all 16 starting workflows on the exam. Keep 3
  distinct resource-eligible tool subsets; select the better review setting
  within each subset. For a paper without context, use the frozen selection
  ranking to choose only non-RAG workflows, before any exam grades exist.
  No exam-grade-based answer choice is approved. Apply the confirmed ranking
  and deterministic residual-tie rules below.
- The actual exam scope is complete papers 1 through 8, not a small prefix.
  Process one course at a time and its papers one at a time; only the active
  paper's independent jobs run concurrently under shared limits. Complete the
  course's practice/selection once, freeze its ranking and reuse it without
  learning from its exam grades. Freeze mapping/order before launch and account
  for paper outcomes/reports before advancing. Preserve historical baselines
  and existing quarantines. The six practice models do not narrow the agreed
  full eligible exam-model cohort.
- Held-out shortlist tie-breaks are higher weighted score, then fewer failed
  answers, then fewer model requests, then more harness components. Report
  accuracy ties honestly. Count each enabled calculator/web/RAG/review component
  once; repeated calls and underlying submodules add nothing. Exclude fixed C3.
  Resolve an otherwise exact tie by fixed canonical condition-ID order;
  this ordering does not replace the coaching-edit
  rule that keeps the incumbent on an equal score.
- Keep configured retrieval fallbacks and notify every use with safe method,
  reason and affected-condition metadata in the authorized dashboard/report and
  progress notifications. Reuse existing approved-source fallback seams; freeze
  the chain and finite allowances. Record clean/degraded results separately.
  No-context RAG skips are expected eligibility decisions, not retrieval faults.
  Preserve source hashes/permissions, budgets and original outcomes; fallback
  authorization never permits unsafe sources, index rebuilds or a live-web escape
  from frozen practice. After every configured fallback fails, continue with
  remaining permitted tools, preserve the answer and explicitly mark retrieval
  unavailable/degraded. The human confirmed this terminal behavior. It does not
  turn a failed configured retriever into an expected no-context skip.

## State and context requirement — confirmed

The API has no assumed cross-request conversation memory. The runner builds
explicit request packets from local state and persists the accepted policy,
per-case scorecard, feedback, tool evidence and request/attempt identities.
Maintain separate state by course, candidate, model, question and step.

Every coaching update must have the complete structured coaching scorecard and
accepted-policy history available, including the initial policy and earlier
case failures/regressions. Send the relevant evidence explicitly; do not assume
that storing an archive means the model sees it. Replace the old last-three-
designs/clipped-trace shortcut with a deliberate context policy that cannot
silently discard earlier cases. Detail retrieval/summary limits must be visible
and preserve case coverage; overflow cannot silently privilege the latest case.

Within one solving question, each follow-up includes its permitted question
context, current stage instructions, draft and relevant tool outputs. Calculator
state and drafts do not leak into unrelated questions or model jobs. Exam
requests receive the frozen policy and approved resources, not coaching answer
keys, held-out selection feedback or the proposer's private notebook. Provider
history is not a substitute for these explicit packets.

Required tests: the one proposal has all six questions across all six models and
the initial policy, including the first case; concurrent completion order does
not change deterministic packet order; no early proposal before stage completion;
feedback from all coaching cases is accounted for; earlier correct/incorrect
outcomes and policy lineage survive final consolidation; a new question/model
has isolated working state; interruption preserves durable attempts and outcome
identities; exam packets exclude coaching keys and protected evaluation data.
This fuller context mechanism is not implemented yet.

The human separately approved projecting oversized coaching history into the
initial policy, all six coaching-question contexts, complete six-model scorecards
and concise per-case feedback, while retaining full raw traces on disk. Freeze
and report the projection, source hashes and omitted details; no case disappears
or gains recency weight. Use the verified token budget, not arbitrary half/third
clipping. The current single consolidated proposal already is the final full
policy-draft pass incorporating every coaching question; no per-question edits
or extra final proposal are restored by this clarification. If mandatory inputs
still cannot fit, report the context limit rather than silently dropping cases.

## Final choices — current status

The global README contains the authoritative wording and recommendations:

1. **Confirmed:** initial synthetic question draft plus at most two semantic
   correction versions; if still invalid, leave course preparation incomplete
   without dropping cases.
2. **Confirmed:** do not run additional matched seed-control exams. Run only
   the top three practice-selected workflows and compare with preserved existing
   baselines. New controls may be requested later; historical differences cannot
   isolate the effect of coaching from changed tools/context and other variation.
3. **Confirmed:** if a course has no accepted coaching edits, continue with its
   selected unchanged workflows and exam stage under the normal launch checks.
   Label this as workflow selection without accepted instruction improvements.

The human accepted choice 1, rejected extra controls in choice 2, and chose
continuation for choice 3. Earlier control/pause recommendations are superseded.
The design discussion is complete, but the human will separately authorize
implementation start; no scoping or coding begins during README completion.
Exact model access, case validation/artifact hashes, resource compatibility,
request ceilings and implementation/test details are engineering/launch gates;
real cases/provider access are not prerequisites for offline coding. Residual
exact ties use canonical condition-ID order, reported as ties without extra runs.

## Relationship to the implementation README

`README_HYBRID_TOOL_SEARCH_IMPLEMENTATION.md` is the consolidated global plan,
including the confirmed roster and cumulative coaching-state requirements.
This session record tracks the settled decisions; the earlier four-condition,
96-case proposal is retired. Implementation is on hold until a separate human
start instruction; frozen execution gates also remain mandatory before runs.

## Implementation-stage clarification — adaptive output budget

The human confirmed keeping the existing adaptive output allocation. Output
ceilings are upper bounds, not minimum reservations. Preserve original context-
aware allocation and its deployment ceiling without inventing a fixed minimum.
