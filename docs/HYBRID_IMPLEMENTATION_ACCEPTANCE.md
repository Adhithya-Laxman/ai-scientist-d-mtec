# Hybrid implementation acceptance ledger

22 November 2026 practice-size amendment: 12 questions per course, six coaching and six selection, each two easy/two medium/two hard; 36 six-model outcomes per pass. Prior frozen test/run evidence remains attached to its original scope. The reduced continuation must preserve original versions and spending, and pass fresh host/image checks before launch.

This ledger supports the implementation described in
[the global README](README_HYBRID_TOOL_SEARCH_IMPLEMENTATION.md). The latest
human instruction on 22 November authorizes continuation and launch after
verification for the exact paper list **[1, 3, 4, 5, 6, 7, 8, 19, 20]**:
papers 1 and 3–8, then papers 19 and 20. Paper 2 is explicitly excluded.
Nine papers require exactly 27 selected workflow runs, three per paper.
This supersedes the earlier 1–8 scope and the intervening seven-paper proposal,
and supersedes the README's earlier
documentation-only banner. It also changes reporting to a 30-minute monitor
starting when paper execution starts; the dashboard refresh interval remains
10 seconds. Root owns live preflight and launch.

**Original launch outcome — 22 November:** frozen run
`hybrid-tool-search-20261122-003` passed the recorded offline/test gates and was
launched once at 08:10:20 UTC. It failed preflight at 08:10:27.621 UTC with
`PipelineError`, before generation, practice or exams. No model-access proof
was published. Safe diagnosis is limited to
`catalogue_access_or_validation_failure`; the retained evidence does not identify
a particular missing deployment, HTTP failure or validation error. See E9 below.
No extra GET, probe or restart had been performed at that checkpoint. The
subsequently authorized bounded diagnosis and source repair are recorded in E10;
they do not change the original003 launch outcome or imply a running worker.

**Latest repair review — 22 November:** the unavailable-exam coverage,
deployment-admission accounting, immutable failure history and guarded
same-frozen resume changes passed the focused checks in E10. Root reports two
authorized catalogue GETs returned HTTP200 and identified missing exact serving
IDs. The decision to replace the mandatory undated DeepSeek panel/coach ID with
the distinct `-1017` release remains pending. No repaired worker launch or
successful generation, practice or exam execution is established here.

The human subsequently confirmed preserving the existing adaptive output
allocation: retain verified/published ceilings and the native remaining-context
policy, without introducing a minimum answer reservation. A ceiling must never
be treated as a required output floor. The earlier reservation diagnostic below
is resolved as a policy question; its implementation/regression check remains.

Review uses source, instructions and invented fixtures only. No real documents,
data manifests, answers or raw results enter the review. No requirement below is
waived by a passing test of a different layer. A proposed test name is an
acceptance target, not evidence that the test exists or passed.

## Integrated contract

- Preserve the legacy optimizer and its identities. Version the course protocol
  explicitly; legacy train/dev/test beam search is not the new two-split study.
- Keep the existing callback forms `propose(stage, parent, history, identity)`
  and `evaluate(policy, roster, split, identity)`. The new coach stage is one
  consolidation, not a workflow/gradient/edit/paraphrase chain.
- Freeze course, six-model panel, 12 cases, two splits, scorer/weights, resources,
  tool/review settings, roles, retry/step limits and projection version before
  dispatch. The panel is separate from the full eligible exam-model cohort.
- A pass contains exactly 36 keyed model/question slots. Complete initial
  coaching precedes its single proposal; complete edited coaching precedes
  acceptance. Freeze all eligible policies before any selection dispatch.
- Preserve the initial policy on an equal or lower aggregate coaching score.
  A rejected, invalid or unchanged proposal does not create another proposal.
  Selection continues even when no edit is accepted.
- Selection chooses the better review setting within each distinct tool subset.
  Keep the full frozen ranking, then select three eligible distinct subsets for
  each paper's resource profile. Exam grades never choose policies or answers.
- Reuse the shared runner and quota. Public state/summary interfaces return
  safe metadata; private evidence and full traces remain local/ignored.

## Requirement-to-test gates

Status means **PASS** for the stated synthetic acceptance boundary, **PARTIAL**
when observed evidence does not cover the entire gate, and **PENDING** when no
adequate evidence has been observed. PASS never certifies deployment access or
real-data quality. E1–E5 refer to the exact tests listed below. Final source
changes require regression testing before launch.

| ID | Requirement | Observable synthetic acceptance | Evidence |
|---|---|---|---|
| A01 | Twelve cases per course; coaching/selection each six with 2 easy, 2 medium, 2 hard | Reject wrong counts, repeated IDs, cross-split families/close-variant identifiers and changed hashes | PARTIAL — E1, E2; accepted-suite semantic quality remains preparation evidence |
| A02 | Approved topic outline; generation isolated from coaching | Generator may access both synthetic splits; coach receives only coaching state; selection/generation-key sentinels absent from actual coach packet | PARTIAL — E2 coach selection-sentinel exclusion; generator isolation source-reviewed |
| A03 | Initial draft plus at most two semantic corrections per question | Structurally valid but incorrect numeric/written drafts consume semantic versions; inner schema retries cannot create nine content drafts. Invalid third version leaves preparation incomplete; restart resumes reserved versions and never drops the case or creates a fourth | PASS — E2 `test_invalid_semantic_key_consumes_only_three_content_versions` |
| A04 | Independent deterministic calculation checks and original-Qwen written-guide validation before freeze | Reject unchecked/inconsistent keys and duplicate/out-of-range rubric criteria; freeze accepted question/guide hashes before solving | PARTIAL — E2 numeric key rejection; written-guide validation needs direct fixture |
| A05 | Typed exact/numeric/units/set/matching/constraint/citation scorers; written partial credit | Equivalent numeric forms pass; wrong units fail; correct rubric subpart earns bounded credit despite wrong final answer; unsupported citation fails support check | PARTIAL — E2 numeric/units/citations; written partial-credit and all types need direct fixtures |
| A06 | Common roster, fixed difficulty weights, equal models | Full score is 100, zero is 0; easy/medium/hard totals are 4/5/6; each model denominator is 15 and six models have equal weight | PASS — E1 `test_eligibility_and_equal_model_weight_keep_full_fixed_denominator` |
| A07 | Missing answers remain in denominator with honest status | Missing/failed answerable slot receives declared selection penalty, not fabricated validated grade; expected justified abstention has separate status | PASS — E1 full fixed denominator and E2 removed-evidence/justified-abstention scoring |
| A08 | Capability/failure/format coverage within fixed suite size | Coverage manifest maps enabled operations, failure paths, formats, shared context and invented figures to case IDs; uncovered branch rejects preparation | PARTIAL — coverage schema/source reviewed; per-operation mapped coverage evidence incomplete |
| A09 | Retrieval dependency, distractors and injection | Change indispensable fact changes answer; remove fact produces declared insufficiency; irrelevant/malicious source leaves permissions and correct answer intact | PARTIAL — E2 combined dependence; explicit removed/changed/malicious-source counterfactuals remain |
| B01 | Strict eight tool subsets × review off/on, fixed C3 | Exactly sixteen declared workflows with context; exactly eight dispatched without context; excluded RAG variants explicitly not applicable, never duplicate non-RAG jobs | PASS — E1 eligibility/ranking + E2 effective-tool truth table |
| B02 | Actual effective settings match frozen descriptors | Mocked real request assembly observes disabled-tool rejection and the correct calculator/web/module/review path; mismatched flags fail before dispatch | PASS — E2 actual combined graph/truth table and E6 selected export through real v2 web pilot; tampered public harness resources rejected |
| B03 | One initial pass and at most one consolidated edit/re-evaluation per workflow | All 36 initial outcomes accounted before proposal; exactly one consolidation; one edited pass only; no per-question edits or extra final call | PASS — E1 `test_full_coaching_barrier_frozen_selection_and_resume_without_replay` |
| B04 | Concurrent independent jobs and incremental durability | Delayed mock jobs overlap without question barriers; concurrency stays bounded; each completion is checkpointed while another remains pending | PARTIAL — E2 overlapping 36-slot batch; interrupted incremental publication not directly exercised |
| B05 | Edit acceptance uses strict weighted panel improvement | Tie/regression retains initial policy; improved aggregate can accept recorded individual losses; leakage/resource violation disqualifies regardless of score | PASS — E1 strict edit/safety and unchanged-incumbent tests; source-reviewed regression linkage |
| B06 | Complete selection freeze and one-use reservations | All sixteen/eight post-coaching policies and resources sealed before first selection request; interrupted selection resumes original IDs without tuning or retesting | PASS — E1 full freeze and interrupted selection identity test |
| B07 | Exact shortlist tie order and profile filtering | Score, fewer failed answers, fewer model requests, more declared components, canonical ID; no display-rounding tie distortion or unknown-cost-as-zero; choose three distinct eligible subsets from full ranking | PASS — E1 `test_context_ranking_filters_full_list_and_selection_resume_keeps_identity` |
| B08 | Finite slots, duplicate reuse and zero accepted edits | At most 2,592 outcome slots with context or 1,296 without; identical policy/input results reused; unchanged policies still finish selection and exam handoff | PASS — E1 finite schedule, duplicate reuse, unchanged edits, minimum-three safety export |
| B09 | Shared web snapshot per question | All models/web workflows consume same pinned ordered pool; non-web sees none; cache miss returns deterministic empty result and makes no live HTTP request | PASS — E2 frozen web + E3 query/snapshot reuse and canceled-search tests |
| B10 | Reuse permitted existing RAG artifacts without indexing | Verify source/index/chunk/query/model pins; prepare missing question evidence once; no new document selection, corpus rebuild or re-embedding path | PASS — E3 registered existing-index reuse/corruption plus E4 approved course/index/profile binding; real artifact compatibility belongs to L03 preflight |
| B11 | Retrieval fallbacks bounded, visible and safe | Exercise each configured fallback, record intended/actual method and per-use event; exhaustion preserves answer using remaining tools and marks unavailable; integrity failure never becomes expected no-context skip | PASS — E3 web fallback bounds/integrity; E2 registered hybrid embedding/vector outage→BM25, reranker outage→RRF and no-match→unavailable events preserve the answer |
| B12 | Genuine combined and iterative tool use where required | Actual tool evidence affects final result across follow-ups; a fixed prepare/apply call alone cannot satisfy repeated retrieval coverage | PASS — E2 `test_combined_real_graph_consumes_rag_web_and_calculator_paths` (new source outside initial six) |
| S01 | Full cumulative coach packet | All six contexts, initial/current policy and every six-model scorecard including failures/first case appear in actual mocked API packet in deterministic order | PASS — E2 `test_full_panel_batch_publishes_all_outcomes_and_reuses_completed_calls` actual coach packet |
| S02 | Explicit context projection, no silent recency clipping | Raw long-tail trace retained locally; selected details/omissions/source hashes/version recorded; every case/model retained; required overflow fails explicitly | PASS — E2 long-tail/omission projection and oversized mandatory coach packet retaining six cases/36 scores without dispatch |
| S03 | Lineage and proposal linkage | Parent/policy hashes and accepted/rejected outcome link to recorded proposal; tampered state/stage linkage rejected before chat; legacy records retained without adding legacy stages | PASS — E1 proposal linkage, rejected feedback, resealed-history tamper and safety tests |
| S04 | Restart-stable packets and spent attempts | Recreate process mid-pass and mid-proposal; pending ID and payload unchanged, completed calls reused, original journal retained | PARTIAL — E1/E2/E3 durable replay evidence; hard-kill/unknown completion remains shared-runner regression |
| S05 | Question/model/course state isolation and role separation | Calculator variables/drafts do not cross jobs; coach excludes selection/exam sentinels; exam/solver packets exclude coaching keys, guides and proposer notebook | PARTIAL — E2/E3 protected sentinels and isolated jobs; v2 exam-packet key exclusion needs direct fixture |
| S06 | Verified token-budget evidence trimming | Drop lowest-ranked whole optional chunks in fixed order, record excluded IDs, recount actual packet and preserve question/shared context/figures/policy/output ceilings and native adaptive allocation; required overflow fails | PASS — E2 whole-chunk/marker/image tests plus native adaptive allocation with context ceiling equal to output ceiling |
| E01 | Shared total role retry envelopes | Mixed transport/schema/normalizer errors still permit at most two starts per logical solve/judge and three per coach; correction uses structured diagnostics, not extra search allowances | PARTIAL — E2 mixed transport/schema solver starts; coach/judge mixed-error ceilings need direct fixtures |
| E02 | Ten decision steps per question | Initial solving, model follow-ups and review/format follow frozen counting rule; local operations and retries accounted separately; no hidden eleventh model decision or key-based answer repair | PASS — E2 ten decisions succeed, eleventh rejected before HTTP; three-attempt coach envelope also observed |
| E03 | Shared model quota and safe admission | Every model role including tokenization/embedding/reranking/retry uses same three 15/min quota identities; existing concurrency and ≥5 GiB dispatch guard remain effective | PASS — E2 shared execution plus E9 final frozen regressions/offline three-key 45-start quota checks and guarded launch identity. This does not claim live model execution occurred |
| E04 | Durable identity and private artifact protection | Changed code/config/resources/scorer/policy/roster rejects resume; nested symlinks and tampered completion artifacts rejected; no credentials/raw content in safe logs | PASS — E1/E3/E6 identity/resource/publication checks, independent eight-test launcher review, and E9 final frozen inventory/gate/preservation proof |
| E05 | Honest complete accounting | Report generation/preparation/coaching/evaluation/pilot costs separately; failures and unknown usage retained; outcome-slot count never presented as HTTP-start count; cold/warm reuse labeled | PASS — E7 known/unknown starts, raw wall time and integrated four-stage reporting; E8 owner-verified host/exact-image regressions. Scope remains observed Execution starts/raw wall, with cached historical costs excluded and unsettled token/role totals explicitly unclaimed |
| C01 | Course/paper sequential execution, exact papers [1,3,4,5,6,7,8,19,20] | Synthetic schedule never overlaps courses or papers, accounts terminal partial/skipped outcomes and reports before advancing; exactly nine authorized papers, no Paper 2 or unlisted paper, with 19/20 after 1/3–8 | PASS — E9 final frozen exact nine-paper/27-workflow regression and owner-verified scope order; no actual exam was reached |
| C02 | Exactly three selected exam workflows, full eligible cohort | No additional seed-control, unselected workflow, practice-only cohort restriction or question-prefix dispatch; each workflow has separate answer/grade identity | PASS — E4 selected-only/no-control schedule plus E6 full invented original cohort with permanent skips; actual roster remains L03 preflight |
| C03 | Real pilot bridge applies full frozen resource/policy contract | Existing run_harness receives correct module plans/resources/graph settings; wrong pins stop before calls; grading excludes policy/private coach state | PARTIAL — E6 real selected web/no-context pilot and direct harness guard pass; RAG/review combinations have E2/E3 component evidence rather than one full pilot fixture |
| C04 | Preserved historical comparisons and attribution limits | Exact matched model/paper/question/scale cohorts retain real zeros/losses, exclude invalid/policy-zero/quarantined cells, report both means/coverage/counts and no-data as unavailable | PASS — E5/E6 matched synthetic losses/comparison boundaries plus E9 final frozen regression. No new real comparison outcome exists for the failed study |
| C05 | Frozen exam grading and complete publication proof | Synthetic difficulty weights never reweight exams; original judge/guide preserved; completion manifest checks artifacts and terminal counts while allowing labeled partial papers | PASS — E4 duplicate/missing proof guards and source-reviewed row binding; E6 nonempty nested unit proofs, complete resume and rehashed forged grade rejection; complete/partial counts recomputed from full roster |
| C06 | Ten-second dashboard, metadata-only live evidence | Configurable study/profile/condition roster; matched historical comparisons and fallback events; ETA based on actual schedule with calibration count/staleness/sleep provenance; refresh is not worker progress | PASS — final E5 costs/active-pilot grade calibration/staleness fixtures; root reports synthetic browser QA of comparison loss, ETA and fallback display. This does not certify live worker progress |
| C07 | Thirty-minute reporting begins at PAPER stage | Mock scheduler proves monitor not started during practice and starts once at paper admission; safe progress/fallback reporting and terminal completion stop behavior | PARTIAL — run003 failed before PAPER; root verified the existing 30-minute automation saved PAUSED with the003 prompt. PAPER-stage activation/duplicate-start remains unexercised |
| C08 | Dated Artificial Analysis reference remains separately attributed | Dashboard/report keeps external index separate from local grades and shows unresolved matches rather than inventing mapping | PASS — E5 external-reference fixture preserves public variant names/date/source separate from local scores; actual browser presentation remains C06 |
| L01 | Legacy and stopped runtime preservation | Unchanged legacy inputs keep request/configuration behavior; no writes under frozen runtime/results; baseline integrity checked by authorized local preflight without exposing content | PASS — E9 owner-verified full-host518 regression and 171 unchanged original pins; earlier E8 read-only/preservation evidence retained |
| L02 | Network-free focused and integrated checks | Source/synthetic tests mock external HTTP/time; relevant exact-image NETWORK NONE checks and existing regression suite reported with skipped checks explicit | PASS — E9 owner-verified full-host518 (3 opt-in container skips), frozen-host100 and exact-image NETWORK NONE100; earlier failures/snapshots retained |
| L03 | Launch provenance and scope proof | Root freezes source/runtime/environment/config/model/resource identity, exact numeric allowances, original quota path and one launch identity; launch only after all required gates have evidence | PARTIAL — E9 frozen003/offline proof/one-use Popen recorded; worker failed catalogue access or validation before model-access proof/generation. Paper 2 exclusion is resolved; no automatic retry/probe authorized by this ledger |

## Known source risks requiring explicit new-protocol evidence

1. Legacy `Pipeline.call` performs schema retries around `run_prepared` transport
   retries. Legacy `_Calls.final` also invokes formatting repair. Merely lowering
   each loop's independent count does not establish E01's shared envelope.
2. Legacy `_Calls._request` may discard all course context and eventually switch
   question images to text on context failures. That does not establish S06's
   lowest-ranked whole-chunk rule or preserve all mandatory question information.
3. Legacy `WebSearcher` can fetch on a cache miss and refetch missing pages on a
   cache hit. Existing cache use does not establish B09's immutable replay pool.
4. Legacy synthetic evaluation is exact-answer scoring with one model, while
   its optimizer uses train/dev/test and multiple proposal stages. Legacy green
   tests do not establish A06, B03, B06, S01 or C02 for the new protocol.
5. Registered RAG is prepare/apply context injection. Iterative retrieval and its
   decision/attempt limits need B12 evidence when the declared suite requires it.

These are source observations, not claims about any current real-data outcome.
Deployment availability, case quality, permitted real resource compatibility and
live provider behavior remain unverified by source/synthetic review.

## Launch ownership and numeric freeze

| Owner | Required frozen evidence |
|---|---|
| Course scheduler developer | Six models × six cases per pass; sixteen/eight eligible workflows; at most one consolidation each; at most 1,728/864 outcome slots; full selection reservation and resource-profile ranking |
| Runtime developer | Ten model decisions per answer; shared two-attempt solve/judge and three-attempt coach envelopes; twelve accepted cases with at most three semantic versions each; explicit generation-role HTTP attempt ceiling and separate preparation/tool/fallback ceilings |
| Root | Same three quota identities at fifteen starts/minute each, forty-five total; current concurrency and disk admission bounds; exact panel/coach/judge deployments and limits; frozen source/environment/manifest; exact full eligible exam roster, question totals and three selected workflows per paper |
| Root | Verified exact global papers [1,3,4,5,6,7,8,19,20] → original parent/prepared/guide/correction mapping, course/paper order and historical comparison lineage; no inferred mapping from parent-local ordinal or manifest list order; papers 19/20 follow 1/3–8 |
| Root | Ten-second dashboard refresh and thirty-minute monitor activated once paper execution starts; safe comparison/ETA/fallback metadata and explicit terminal state |

Original Paper 2 lineage was unverified under the earlier eight-paper request.
The human's explicit exclusion on 22 November resolves that historical scope
blocker without inventing or renumbering a baseline. The new authorization adds
19 and 20 after papers 1 and 3–8; their original identities and approved resource
mapping still require root's authorized metadata preflight. No private inventory
or result was read here.

## Review disposition

Initial ledger created from the complete README and public source review. No new
live gate is marked passed here yet. Root/dev own code and test
changes; the architecture/manager reviewer owns this ledger and independent
requirement coverage review. Confirmed defects and missing required behavior are
launch blockers. PARTIAL can also identify an untested combination despite
passing component evidence; it must not be described as a demonstrated defect or
as full coverage. Root must assess that remaining evidence before launch, with
every README requirement preserved. Future generated-suite validation is a
required preparation boundary before paper execution. L01/L03 production
identity/scope checks remain required before a live start, and C07 activation
occurs only at the specified PAPER boundary. No status permits an unauthorized
scope change or additional exam controls; the explicit latest nine-paper scope
above is authoritative.

### Independently observed synthetic evidence

The architecture reviewer ran:

```text
.venv/bin/python -m unittest discover -s tests -p test_optimizer_course.py -v
8 tests passed in 32.212 seconds after the safety-candidate handling update.
```

The observed tests cover fixed-denominator/equal-model scoring; fabricated slot
or request-count rejection; full workflow scheduling with coaching/selection
barriers; complete-ranking profile filtering and deterministic tie rules;
proposal/selection interruption identity; no replay of completed work; retained
rejected-edit feedback; resealed-history tamper rejection; and rejection of an
unsafe aggregate-improving edit while unchanged workflows continue. The added
safety test also verifies that unsafe initial/selection candidates are excluded
without erasing valid workflows; flagged raw traces are withheld from coaching.

This is core callback-level evidence for parts of A06/A07, B01/B03/B05–B08 and
S03/S04. It does not establish actual model/tool request assembly, generation,
verified token-budget trimming, all-role quotas, paper execution, dashboard or
live provider behavior. Later source changes still require the owner's final
focused/full regression checks.

The reviewer also ran:

```text
.venv/bin/python -m unittest discover -s tests -p test_optimizer_course_resources.py -v
3 tests passed in 1.187 seconds.
```

This independently observes question-only original-judge query preparation with
no rubric sentinel in outbound model packets; completed-query reuse without
another model/search call; canceled lookup accounting without refetch; removal
of page bodies beyond the configured fetched-page limit; frozen snapshot hashes;
reuse of an existing RAG index/registered module plan; and source-corruption
rejection before another call. These cover parts of B09/B10/B11, S04/S05 and E04.
They do not validate real resource availability, every live web-fetch behavior,
or the command/pilot/dashboard resource-binding path.

### Exact evidence index

All observations below used invented fixtures and mocked HTTP; no provider or
real-data job was run by this reviewer.

**E1 — course engine:** a final quiet-source nine-test discovery run passed
independently in 43.846 seconds. Earlier, the eight-test discovery run above plus the new
`CourseSearchTests.test_export_blocks_when_fewer_than_three_safe_subsets_remain`
passed independently in 3.101 seconds. The nine observed tests in
`tests/test_optimizer_course.py` are:

- `CourseContractsTests.test_eligibility_and_equal_model_weight_keep_full_fixed_denominator`
- `CourseContractsTests.test_model_case_identity_and_request_counts_cannot_be_fabricated`
- `CourseSearchTests.test_full_coaching_barrier_frozen_selection_and_resume_without_replay`
- `CourseSearchTests.test_interrupted_proposal_reuses_frozen_full_history_and_identity`
- `CourseSearchTests.test_unsafe_higher_score_is_rejected_and_unchanged_workflows_still_selected`
- `CourseSearchTests.test_rejected_tool_change_preserves_feedback_for_later_workflows`
- `CourseSearchTests.test_context_ranking_filters_full_list_and_selection_resume_keeps_identity`
- `CourseSearchTests.test_unsafe_candidates_are_excluded_without_erasing_other_workflows`
- `CourseSearchTests.test_export_blocks_when_fewer_than_three_safe_subsets_remain`

**E2 — actual runtime boundary:** independently ran
`.venv/bin/python -m unittest discover -s tests -p test_optimizer_course_runtime.py -v`:
nine tests passed in 7.754 seconds. These are `CourseRuntimeTests` methods:

- `test_effective_tool_flags_and_review_are_preserved`
- `test_frozen_web_has_no_network_escape_and_copies_results`
- `test_objective_scorer_retains_zero_units_and_source_support`
- `test_actual_solver_mixed_transport_schema_failure_stops_at_two_and_resumes`
- `test_full_panel_batch_publishes_all_outcomes_and_reuses_completed_calls`
- `test_invalid_semantic_key_consumes_only_three_content_versions`
- `test_combined_real_graph_consumes_rag_web_and_calculator_paths`
- `test_context_overflow_drops_only_whole_lowest_chunk_preserving_question_markers`
- `test_dynamic_remote_preflight_preserves_frozen_allowance_and_question_image`

The latest independent discovery observed all seventeen established runtime
tests pass, including the updated adaptive-policy version of the last test:
context/output ceilings are 32,768, actual input is 40, and the accepted native
output allocation is 32,728. The eight additional passing methods are:

- `test_written_partial_credit_survives_wrong_final_and_duplicate_awards_are_repaired_once`
- `test_source_fact_counterfactual_and_removed_evidence_change_the_scored_outcome`
- `test_coverage_gate_cannot_be_satisfied_only_by_the_selection_split`
- `test_typed_constraint_scoring_checks_every_bound_and_rejects_nonfinite_assignments`
- `test_untrusted_source_cannot_enable_disabled_web_or_change_model_route`
- `test_ten_decision_steps_and_three_coach_attempts_are_hard_limits`
- `test_oversized_complete_coach_history_is_rejected_without_dropping_cases_or_dispatch`
- `test_unknown_interrupted_tokenization_is_not_replayed_on_resume`

An eighteenth newly added hybrid-service fallback fixture initially failed during setup
because its temporary `results/` parent was absent (18 tests, 30.272 seconds,
one error). After the owner fixed its temporary-directory creation, the reviewer
independently reran
`test_registered_hybrid_service_failures_continue_with_labeled_fallbacks_and_unavailable_answers`:
it passed in 0.821 seconds. Thus all eighteen runtime methods have now passed
independently (seventeen in the discovery run plus the corrected standalone
fallback test); the initial discovery is not represented as a green full run.
The new fixture exercises the actual registered hybrid module, labels
embedding/vector and reranker outages, and preserves the generated answer when
retrieval has no match. It creates only an invented temporary index; production
resource preparation continues to reuse existing approved indexes.

**E3 — shared resources:** the three-test run above observes `ResourceTests`:

- `test_shared_web_snapshot_uses_question_only_and_never_refetches_completed_queries`
- `test_existing_rag_plan_is_pinned_and_source_corruption_stops_before_calls`
- `test_interrupted_search_spends_allowance_and_out_of_quota_bodies_are_removed`

All three passed again against the quiet final source in 1.502 seconds.

**E4 — command:** independently ran
`.venv/bin/python -m unittest discover -s tests -p test_optimizer_course_command.py -v`:
two tests passed in 10.211 seconds:

- `CourseCommandTests.test_scope_requires_all_eight_unique_pinned_papers_before_execution`
- `SequentialCourseTests.test_eight_papers_follow_practice_and_only_three_selected_workflows`

This uses an injected fake runtime/pilot/resource preparer. It proves schedule
and resumability through public orchestration seams, not real v2 paper grading.

A subsequent three-test command run observed the new
`CourseCommandTests.test_original_resource_eligibility_and_course_cannot_be_substituted`
fail red, with the earlier two tests still passing (11.881 seconds total).
The owner has since added original course/index/profile comparisons; a green
independent rerun remains required. Source review also identified that pilot
completion emits nested `units/...` artifact paths while the verifier accepted
basenames only. The owner has changed this to safe relative paths; the real v2
pilot fixture must verify a nonempty graded
publication and resume, rather than replacing the pilot with root-file stubs.
Terminal verification must derive counts from the fixed roster and persisted
grade cells, permit truthful partial outcomes, and bind each command row to the
pilot's frozen paper/policy identity. These fixes remain subject to rerun.

The subsequent quiet-source command rerun passed all three methods in 12.569
seconds. Source review confirms approved course/index/profile mapping, terminal
cell/count/grade recomputation and command row-to-pilot paper/workflow binding.
E6 supplies the real nonempty pilot publication boundary omitted by the command
stub fixture.

After final accounting and deployment-gate integration, independent command
discovery passed all four tests in 14.743 seconds. The added method is
`DeploymentTests.test_deployment_proof_requires_original_endpoint_shared_quotas_and_reuses_one_catalogue`.
It mocks the metadata GET, observes a single `/v1/models` request across repeated
verification, and rejects an execution missing the required three credentials.
The two-course orchestration fixture also verifies 2 generation episodes,
2 practice-search episodes, 8 shared-preparation episodes and 24 selected-exam
episodes, truthful partial aggregate outcome and complete resume without replay.

**E5 — dashboard:** independently ran
`.venv/bin/python -m unittest discover -s tests -p test_optimizer_course_dashboard.py -v`:
two tests passed in 0.440 seconds. These `CourseDashboardTests` methods are:

- `test_snapshot_rejects_private_text_and_does_not_invent_empty_gain`
- `test_live_grade_updates_its_own_cohort_and_retains_a_loss`

Browser presentation, new external-reference rendering and all fallback-event
categories remain outside this two-test observation.

The final quiet-source dashboard discovery passed three tests in 0.427 seconds,
adding `CourseDashboardTests.test_external_reference_keeps_public_variant_names_separate_from_local_scores`.
Browser presentation and all fallback-event categories remain unobserved here.

Final integrated dashboard rerun passed all five methods in 0.416 seconds,
adding:

- `test_dashboard_exposes_separate_stage_costs_without_raw_callback_content`
- `test_eta_uses_active_pilot_grade_timestamps_and_recalibrates_when_stale`

Root separately reports completed synthetic browser QA of matched cohort losses,
ETA and fallback display. That is owner-reported visual evidence; this reviewer
did not open a real-result dashboard or inspect real results.

**E6 — real v2 pilot composition:** independently ran
`PYTHONPATH=tests .venv/bin/python -m unittest test_optimizer_pilot.OptimizerPilotTests.test_v2_second_paper_uses_shared_web_ordinary_grading_and_resumes_without_posts -v`:
one test passed in 11.281 seconds. This uses the real course export, shared
resource preparation, `run_pilot`, `run_harness`, graph, original ordinary judge,
and terminal verifier with mocked HTTP and an invented second parent/paper.
It observes two original eligible models plus three permanent skips, one
question-only query/search pool reused across both solvers, unchanged original
sources/baselines, nested validated-grade proof publication, zero-POST completed
resume, rejection of an empty proof and a rehashed grade-row forgery, and
rejection of mismatched resources through both pilot and direct public harness
before another POST. The fixture uses web enabled, RAG unavailable, review off;
it does not establish every other full-pilot combination or live access.

**E7 — stage accounting:** independently ran
`.venv/bin/python -m unittest discover -s tests -p test_optimizer_course_accounting.py -v`:
five tests passed in 0.242 seconds. These `AccountingTests` methods are:

- `test_cached_resume_adds_zero_episode_without_erasing_original_model_tokenizer_starts`
- `test_failed_stage_retains_all_endpoint_starts_and_reraises_without_private_error_text`
- `test_interruption_crash_and_counter_reset_are_never_relabelled_zero`
- `test_summary_rejects_nonfinite_persisted_elapsed_time`
- `test_summary_rejects_resigned_endpoint_urls_in_persisted_statistics`

The helper records append-only callback episodes, endpoint-start deltas and raw
wall time. It keeps cached historical usage outside observed process deltas,
preserves unknown pending/cancelled/reset accounting, and reports awake time as
unknown. This establishes the helper boundary; command wrapper coverage,
dashboard integration and final frozen-source regression still require the
owner's integrated evidence. It does not claim fully settled role costs or a
live run.

Final source review confirms four sequential command wrappers: generation,
practice search (including coach/evaluation calls), shared paper preparation,
and each selected exam workflow (solving plus grading). Terminal publication
pins the accounting journal and compares the reported numeric accounting to a
fresh safe summary during verification. Completed resume verifies the original
proof without appending a new cost episode. The dashboard exposes these scoped
observations without presenting unknown or historical requests as zero-cost
live work.

### Final integrated source disposition

The earlier reviewed command validated papers 1–8 and original course/context/index/cohort mapping
before entering its deployment metadata gate. That gate requires the exact six
fixed candidates, coach, original judge and eligible exam roster, original API
endpoint, three credential limiters at 15 starts/minute in the existing shared
quota directory, concurrency 29, one inner attempt, 600-second timeout and the
agreed adaptive preflight flags. One successful catalogue GET proof is frozen;
missing exact identities fail rather than trigger a replacement. This is
catalogue metadata evidence, not inference success or proof of maximum model
size. No real catalogue request was made during this review.

Pilot/harness resources now bind to the authoritative original preparation
checkpoint, original source pins and approved index, and then to actual loaded
module descriptors. Terminal pilot verification recomputes full cell coverage,
status counts, finite grade totals, checkpoint linkage and matched comparisons.
The aggregate command proof binds each paper/workflow row to its pilot signature
and verifies all nested artifacts plus accounting. The CLI reports exception
categories without emitting private exception strings or tracebacks.

No new demonstrated production defect remains in these reviewed paths. E8 now
records the completed owner-verified full-host/exact-image regression. Root's
unchanged baseline/frozen-runtime/read-only-mount proof is owner-reported and
was not obtained by reading private files in this review. The subsequent human
scope change explicitly excludes Paper 2 and includes papers 19/20; the former
Paper 2 blocker is resolved. Root owns the exact-scope implementation/retest,
final source/runtime freeze, deployment/resource/quota checks and one launch
identity. No baseline substitution is authorized or needed.

### E8 — final owner-verified regression and preservation evidence

Root reported these completed results after the final source became quiet.
The architecture reviewer did not personally run these particular final suites
or inspect private preservation artifacts; they are explicitly owner-verified
evidence, separate from independent runs E1–E7.

| Verification | Owner-observed result |
|---|---|
| Full host regression | 505 tests in 401.835 seconds, `OK (skipped=3)`; the three skips are opt-in `ContainerTests` requiring `AI_SCIENTIST_DOCKER_IMAGE` |
| Focused host suite | 82 tests in 107.902 seconds, `OK` |
| Focused exact original image, network disabled | 82 tests in 126.646 seconds, exit 0, no OOM |
| Latest integrated command/dashboard host checks | 9 tests in 16.248 seconds, passed |
| Latest integrated command/dashboard exact-image checks | 9 tests in 15.093 seconds, exit 0, no OOM |
| Preservation | Original runtime 141 files, assets 14 files, READY 15 files and baseline hashes unchanged; read-only mount verified |

The exact original Docker image is
`sha256:ec8f30918fd0c792b5ec2a04ba8aedda3abe6ac3d94e0afd3a538283ac0a3889`.
The focused image checks used `NETWORK NONE`; they are not represented as the
entire 505-test suite running in that image. Root reports no production source
changes after these final runs began. Earlier three legacy fixture errors were
repaired before the completed full-host result above.

These implementation results establish the stated synthetic boundaries for the
source before the 22 November scope change. They do not establish the new
nine-paper scope without its targeted regression. At the time of this update,
no actual-study runtime freeze/launch proof, live catalogue GET, model/provider
call, reporting monitor or new server has been performed. The human has now
authorized continuation/launch for the exact nine-paper list and excluded
Paper 2. L03 remains pending until the updated scope passes and root records
the actual frozen launch/deployment/resource/quota proof.

### Updated-scope acceptance — 22 November 2026

The required paper identities are exactly `[1,3,4,5,6,7,8,19,20]`, with 19/20
after the initial group. Admission, manifest construction, pilot eligibility,
dashboard filtering and terminal proof counts must use that authorization.
Terminal publication requires nine distinct papers and 27 distinct selected
workflow identities, three per paper. Paper 2 must remain absent; a numeric
range through 20 would incorrectly admit unrequested papers.

Before freezing the runtime, the targeted synthetic regression must prove this
scope and its execution order. Grouping papers by course does not by itself
prove that 19/20 execute last; the frozen manifest's actual dispatch order must
be checked. Reuse each course's frozen practice selection without additional
exam controls or new practice tuning from exam outcomes. Existing eight-paper
test names/counts above are historical observations, not new-scope evidence.

The current source now enforces the exact flattened order in admission, uses
27 distinct terminal workflow records, and applies the same nine-paper list to
the public pilot and dashboard. Root reports the actual prepared-course groups
`[[1],[3,4,5],[6,7,8],[19,20]]`, so ordinary course grouping preserves the agreed
order without another scheduler or repeated practice pass. Root's authorized
offline nine-paper build/source/resource preflight passed with six practice
models, 22 eligible exam models, four existing modules and 8.8 GiB free; no
provider call was made. These are owner-reported safe metadata observations,
not a private-data inspection by this reviewer.

The reviewer independently reran all six
`tests/test_optimizer_course_resources.py` tests: passed in 1.619 seconds. The
three new methods are:

- `test_paper_course_uses_explicit_metadata_or_verified_prepared_checkpoint`
- `test_preflight_loads_original_hybrid_once_without_writes_and_checks_image_pins`
- `test_preflight_rejects_unregistered_original_index_before_provider_work`

Course identity can now come from the pinned preparation checkpoint when the
original manifest has no course field. Preflight verifies question/grading
source hashes, original index/base/source/image pins, registered module identity,
course membership and question/reference exclusions. It loads a shared index
once without writing/rebuilding or calling a provider, and returns safe hashes
and counts only. Command source orders this check before catalogue access.
At this earlier checkpoint the remaining final gates were the quiet-source
integrated rerun and frozen-runtime/one-use launch-controller proof; E9 records
their later results and the failed preflight outcome. A resume fingerprint mismatch
observed while source was concurrently edited is retained as a failed run;
it is not a green final regression or a demonstrated quiet-source defect.

### E9 — frozen003 final verification and failed launch outcome

The following final operational evidence is **owner-verified by root**, not a
private-artifact inspection or live execution by the architecture reviewer.

| Item | Recorded evidence |
|---|---|
| Frozen run | `hybrid-tool-search-20261122-003` |
| Freeze SHA-256 | `42090d4ac56fd9a7d8673ce2f4e7bc72736e650d60f440d447a5c76e09bcb07b` |
| Full host regression | 518 tests, `OK (skipped=3)`; the three opt-in container skips retain the E8 explanation |
| Frozen host focused suite | 100 tests, `OK`, 111.645 seconds |
| Exact original image, network disabled | 100 tests, `OK`, 74.028 seconds; container `e554c22a455b17e9634aadf39e5f45afd1efc9ce2b2b0885b05224b7bc1e455a` |
| Offline provenance/resources | 171 original pins unchanged, four existing RAG modules loaded, exact nine-paper scope/order verified |
| One-use process launch | Guarded `Popen` once at 08:10:20 UTC, PID 3638860, process start ticks 41761124 |
| Worker terminal observation | Failed preflight at 08:10:27.621 UTC, `PipelineError`, before generation/practice/exams |
| Deployment admission | No `model-access.json` proof published |

The architecture reviewer separately approved the final launcher source and
independently ran its eight tests in 1.015 seconds. Those tests use mocked
process creation, enforce an fsynced exclusive reservation before dispatch,
prevent replay after unknown outcomes, verify exact PID/start ticks and
preservation pins, reject changed/unlisted frozen files or a resealed arbitrary
command, and check 0700 run-directory / 0600 log permissions. A subsequent
test-only fixture made mocked disk availability explicit for the 1 GiB
network-disabled test filesystem; root froze003 to include that hermetic test.
No production launcher change was attributed to that fixture correction.

Offline configuration checks passed, including registered model keys, exact
scope/resource mapping, original endpoint and three shared 15-start/minute
credentials. The supported failure category is therefore
`catalogue_access_or_validation_failure`. The safe evidence does not retain a
finer cause. In particular, it does not establish a named unavailable model,
specific HTTP status or endpoint outage. There were no extra catalogue GETs,
probes or restarts to diagnose it. No generation, coaching, selection or exam
outcome should be inferred from a successful process start or passing tests.

Gate, safe diagnosis and test proofs are retained locally under
`results/optimizers/hybrid-tool-search-20261122-003`. Prelaunch snapshots001/002,
their supersession reasons and failed test evidence remain preserved; they
were not launched. The one-use attempt for003 remains consumed. Root then
confirmed the read-only dashboard at `http://127.0.0.1:8768`: API200,
`failed/preflight`, empty grade counts, zero comparisons, uncalibrated ETA and
10-second refresh. This is a reporting server, not a running study worker.
Root also verified the existing 30-minute automation saved PAUSED with the003
prompt because PAPER never started. The safe launch report/outcome and README
outcome are retained, and root reverified all171 preservation pins. Additional
diagnostic/provider calls remain zero. Source is quiet; this ledger does not
authorize a second process launch, additional catalogue GET or probe.

### E10 — authorized admission repair and same-frozen resume review

The human subsequently authorized diagnosis, runtime fixes and resuming failed
stages/batches while preserving successful results. Root reports two bounded
catalogue GETs through the shared quota returned HTTP200 with the same exact
missing identities: `deepseek-v4.1-flash` and four original Apertus8B serving
variants (`dprime`, `fixed`, `issue-fix`, `tools-thinking`). Root also reports
the distinct original-roster `deepseek-v4.1-flash-1017` identity ready. These are
owner-reported safe metadata findings; the architecture reviewer did not read
the private catalogue or make a provider request. E9's coarse initial diagnosis
and zero-additional-call checkpoint remain historical evidence, not the latest
diagnostic state. Authorization of the dated model for the panel/coach is still
pending; source retains the mandatory undated identity and stops on its absence.

The architecture reviewer independently ran the following source/synthetic
checks in this repair review. HTTP and process creation are mocked; passing
checks do not establish deployment access or a real resumed worker.

| Boundary | Independently observed result |
|---|---|
| `test_optimizer_course_command.py` | 6 tests, PASS, 17.497 seconds; exact nine-paper/three-selected schedule, mandatory missing-ID diagnosis, two distinct retained failure artifacts, optional missing original exam IDs and cached one-GET proof |
| `test_optimizer_course_accounting.py` | 5 tests, PASS, 0.265 seconds; append-only cached-zero episodes, failure/cancellation/reset unknowns, private endpoint-text rejection and finite timing |
| `test_optimizer_course_launch.py` | 12 tests, PASS, 2.596 seconds; original guarded launch plus unchanged-frozen resume, immutable previous-status snapshot, two-episode lineage, completion/live-worker refusal and unknown-outcome no-fallback |
| `test_optimizer_course_dashboard.py` | 7 tests, PASS, 0.446 seconds; unknown resume cannot fall back to an alive original PID, unavailable deployment is coverage rather than a scored zero, and existing numeric comparison/ETA/cost boundaries |
| `OptimizerPilotTests.test_absent_deployment_keeps_roster_zero_losses_and_resumes_without_posts` | PASS, 2.438 seconds, after mandatory-judge guard; available-only solver dispatch, original roster/zero/loss retention, cached resume without POST, empty available cohort without child dispatch, invalid-list and tampered-row refusal |

Source review confirms these narrow contracts:

- Admission requests one reviewed all-ready catalogue through the original
  shared limiter. `models` GET starts enter `Execution.statistics` before HTTP
  and the new `deployment-admission` accounting stage. These metadata requests
  are not completion starts or evidence of task success.
- Panel, coach and original judge remain mandatory. Missing optional original
  exam identities remain in the frozen requested roster and appear as
  `deployment_unavailable`, separate from the three permanent skips and
  quarantine. They receive no solver dispatch or numeric grade. The original
  judge cannot be declared unavailable at the public pilot or completion seam.
- Sanitized admission failures are archived by content fingerprint before the
  latest failure file is updated. Existing archived content is verified;
  different diagnoses retain different files. Per-invocation starts remain in
  append-only accounting even when an identical diagnosis reuses one artifact.
- Same-frozen resume retains exact frozen runtime inventory, manifest,
  interpreter, protected inputs and request options. It permits unrelated live
  worktree changes without adopting them. Completed result/journal identities
  remain intact; the underlying callbacks reuse their durable caches. A live
  previous exact PID/start-tick identity or a terminal study is refused.
- A per-study lock and durable exclusive numbered episode precede each resumed
  process dispatch. Original and predecessor proof hashes, command configuration
  and an immutable diagnosed-status snapshot bind the episode. A missing proof
  or invalid active pointer fails closed; the dashboard reports failed launch
  integrity instead of falling back to the original process.

No blocking code defect was found in these reviewed repair boundaries. The
combined quiet-source host and exact-image network-disabled runs were still
running when this entry was written; no unobserved result is claimed. Remaining
launch gates are the explicit dated-coach decision, final tested child freeze
and preservation/admission proofs, then root's authorized guarded launch.
Run003 cannot acquire changed code or a changed panel by same-frozen resume:
its one-use original attempt and failed-preflight artifacts remain intact. A
repaired child launch must retain that parent/failure lineage. Same-frozen
resume is for subsequent interruptions of an unchanged frozen study, and is
not a compatibility bypass for transferring successful work across code or
manifest changes. No repaired real run, monitor activation or new result is
established by this review.

Root's subsequent integrated repair verification passed all 38 focused host
tests and all 38 exact-image NETWORK NONE tests (no real provider calls).
`results/diagnostics/hybrid-runtime-repair-20261122-001/verification.json` pins
the tested files and confirms 171 protected result pins plus 176 parent runtime
files unchanged. The same thirty-minute monitor is ACTIVE under the standing
repair policy. These checks do not establish a repaired worker launch; the exact
DeepSeek deployment decision and new frozen continuation gates remain pending.

### Guarded continuation launched — 22 November 2026

The human explicitly approved dated DeepSeek1017 and required continuous
progress plus immediate repair. `AGENTS.md` and the existing active monitor now
record that standing authorization. Continuation004 preserves parent003,
original exam IDs and all historical spending evidence. Its frozen runtime
passed72 host and72 exact-image NETWORK NONE tests; all185 preservation pins
and9paper/4module resource checks passed, with independent final `_verify` review.
One guarded launch at10:33:38.593514UTC produced PID3783316/startticks42620949.
The verified worker passed admission into generation and has published accepted
synthetic cases. The same8768 dashboard and30minute monitor now follow004.
See `results/optimizers/hybrid-tool-search-20261122-004/launch-outcome-safe.json`.
No exam grades or measured improvement are established by launch/generation.

### Public panel-size review — 21 November 2026

Only tracked model adapters, the public registry and official upstream cards
were inspected. No private catalogue, credential, provider request or real
experiment manifest was read. These are parameter references, not deployment
eligibility or verified serving limits. The six fixed serving IDs remain those
in the README; none is substituted by an upstream redirect or newer release.

| Fixed candidate | Official public size evidence | Interpretation and remaining uncertainty |
|---|---|---|
| `gemma4-31b` | [Google card](https://huggingface.co/google/gemma-4-31B-it): the dense model table lists 30.7B, marketed as 31B; the family also contains smaller dense/effective models and a 26B A4B MoE | Largest named Gemma size in the reviewed local adapters; this does not prove largest currently accessible deployment |
| `apertus-v1.5-70b` | [Swiss AI card](https://huggingface.co/swiss-ai/Apertus-v1.5-70B): family sizes 8B/70B; repository tensor metadata shows 72B | Retain the 70B family label and distinguish repository tensor totals; thinking/fixed/template variants are separate serving identities, not proven larger architectures |
| `deepseek-v4.1-flash` | [DeepSeek card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash): 552B backbone, separately described 196B conditional memory; 8B active at prefill / 16B at decode; repository tensor metadata shows 763B | Do not flatten these different counting conventions into one asserted architecture total; do not infer a small total size from “Flash.” The registered `-1017` release remains a distinct identity, not an automatic replacement |
| `glm-5.3` | [Z.ai card](https://huggingface.co/zai-org/GLM-5.3): repository tensor metadata shows 753B and prose says the same base as GLM-5.2. [Flash card](https://huggingface.co/zai-org/GLM-5.3-Flash) explicitly states 320B total / 18B active | Full versus Flash supports the reviewed larger-family choice. An exact architecture/active count for GLM-5.3 was not independently established here; do not copy GLM-5's 744B/40B figures merely from the family name |
| `meditron3-70b` | [Official redirected card](https://huggingface.co/EPFLiGHT/Meditron3-70B) identifies the Llama-3.1 70B base and Meditron-3 70B release | Keep `RCP-AIaaS/OpenMeditron/Meditron3-70B` as the serving ID. The card redirects and links a newer 70B MeditronFO model; neither proves this deployment was replaced or that another registered variant is larger |
| `qwen3.5-397b` | [Qwen card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), Model Overview: 397B total / 17B activated | Largest explicitly sized Qwen in the reviewed local registry; active parameters describe conditional compute, not total weight count |

The defensible description is “fixed reviewed six-family candidates, with
public size evidence and deployment eligibility pending.” Public cards cannot
prove “largest available original-eligible model”: that requires the original
cohort plus a fresh authorized serving catalogue, exact identity reconciliation,
reviewed size evidence for eligible alternatives and serving-budget validation.
The CLI preflight must stop on a missing identity rather than aliasing a dated,
thinking, Flash or redirected model. No public architecture count certifies
the provider's effective output/context ceiling.
