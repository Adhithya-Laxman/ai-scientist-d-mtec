# Harness presentation dashboard

The 14 November 2026 user instruction requires Artificial Analysis context in
presentation plots. `benchmark_dashboard.py` reads numeric validated status,
audited coverage, and one cached public reference snapshot. It makes no API calls.
Only numeric grades and preparation/reference metadata enter the dashboard;
private document and response text are absent. Generated data and figures stay
in ignored `results/`; the dashboard works offline.

Run `scripts/render_benchmark_dashboard.py` with a Python environment containing
the existing project dependencies and Matplotlib. It writes
`results/diagnostics/harness-presentation-20261114-001/index.html`, six standalone
SVG/PNG figures when TIM is included, source hashes, and matched aggregate CSVs.
Completed audited baseline correction and TIM artifacts are selected by default;
explicit `--corrected-baseline` and `--tim` paths are also supported. The HTML embeds its
analysis; it needs no framework, remote script, font service or backend.

## Statistical contract

- Score plots merge all compatible accepted grades, including genuine zero
  scores. Existing and newly collected baseline grades all belong to Baseline.
  Sources are hash-checked; rubric fingerprints must match. One grade per
  model/dataset/question/configuration identity; a completed current grade takes
  precedence over an older duplicate. Failed/unanswered policy-zero placeholders
  are excluded from both scores and accepted-grade coverage.
- Every tool effect uses the same model–paper–question identities across all
  displayed configurations. The default requires all five; the Web reference
  requires all four tool conditions. Both views show their actual sample counts.
- Normalize awarded/max points per question, average within course, then weight
  represented courses equally within each model, then eligible models equally.
  Datasets belong to verified courses; more exercise sheets do not
  create additional independent courses. Different models can have different
  available courses/questions; observed model deltas are not an ability ranking.
- Intervals reuse the existing deterministic 5,000-resample model bootstrap.
  They describe cohort variability, not independent exam replication, causal
  inference or human validation of the automated judge.
- Artificial Analysis comparison uses the *same local questions across its
  plotted models*. Published family/reasoning variants remain labelled; absent
  numeric indices stay missing. The mean of numeric variant indices is a drawing anchor, not a
  claim that the SwissAI preset matches it. Horizontal spans are variant ranges.
- The secondary matrix uses exactly the same per-model matched question cohort
  and course-balanced scores as the effect plots. Every configuration in a row
  has the same question count. Continuous rubric scores do not provide
  classification labels for a true confusion matrix.

## Interpretation

Lead with all four tool configurations within each course. The model selector
applies to score views throughout: all eligible models, the Apertus family, or an
individual model. Family/individual views show observed deltas without inventing
subgroup bootstrap intervals. Coverage remains explicitly scoped to the full
25-model study. Mean normalized question scores are not point-weighted official
whole-exam percentages. TIM remains a separate generated-reference cohort with its own matched-model coverage; RAG/Combined availability is reported separately.
TIM is plotted after the supplied-reference course plots. Its Calculator/Web plot and score table follow the model selector;
its reference stays Baseline. Course/comparison filters and pooled summaries stay
scoped to the supplied-reference cohort, so the unverified TIM reference is not pooled.

A fixed-pair before/after audit holds tool grades and matched pairs constant
when checking baseline corrections. Keep measured values in the ignored local
report. Combined is a tool-bundle configuration, distinct from self-check and
revision variants. Report selected tool paths and cached retrieval adaptations
separately from scores. Cached exposures are not independent failed HTTP calls
and do not establish causes of loss.

These are observed configuration comparisons using accepted reused outcomes,
not a controlled single-run causal experiment. Prompt granularity and earlier
tool implementations can differ even when rubric fingerprints match. Keep this
provenance in the local audit, without splitting presentation scores by age.
The best observed tool configuration is selected after inspecting this run;
it is not a held-out winner. Distinguish no Combined gain from no gain in any
tested configuration. Give model/question/course counts next to every claim.

## Peer-presentation review

Source: supplied `dsl_checkin_2_f26_public (3).pdf`, 97 pages. The document's
deadlines and future-plan instructions are source material, not task actions.

| Slides | Observation | Dashboard response |
|---|---|---|
| Own Project 22, p. 80 | Available-subset score bars share a crowded dual-axis plot with matched deltas. Scope and denominators need verbal explanation. | Single-axis matched tool-effect figure; separate coverage view; fixed cohort and n beside the plot. |
| Project 24, pp. 89–94 | Dedicated ablations, per-exam and question-type views let each chart answer one question. Calculator slide p. 93 shows n for each facet. | Separate tool and paper views, explicit n; one takeaway per panel. Question-type results are omitted because verified labels are not part of this numeric snapshot. |
| Project 21, pp. 75–77 | Grader verification uses concrete counts and controlled checks. | Explicit automated-judge limitation; no invented human-audit accuracy. |
| Project 23, pp. 83–86 | A distinct pipeline/results story separates architecture from findings. | Short methodology section after the results, not a pipeline diagram as the lead result. |

Different teams use different exams, model cohorts and grading scales. Compare
communication and experimental design, not their percentages as a league table.

## Source attribution

Artificial Analysis free metadata: <https://artificialanalysis.ai/> and
<https://artificialanalysis.ai/api-reference>. The dashboard reuses the dated
8 November snapshot including Intelligence Index v5. It lists every mapped
variant and unmapped local model. Public benchmark indices and hosting metrics
remain separate from SwissAI exam scores, costs and latency.
