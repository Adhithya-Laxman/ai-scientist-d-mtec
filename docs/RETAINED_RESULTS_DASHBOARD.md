# Retained-paper results dashboard

From the repository root, using the existing dashboard environment:

```bash
.venv/bin/python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8773 --server.headless true --browser.gatherUsageStats false --server.fileWatcherType auto
```

Open <http://127.0.0.1:8773/>. This is the sole maintained dashboard. Older HTML interfaces have been retired.
The numeric snapshot is cached for five minutes; reload the browser to refresh.
There are no paper/course selectors, tabs or collapsed result sections.

The H1/H2/H3 configuration key appears globally, beside each paper and in each
course section. These are frozen course-specific ranks, not model names or
post-hoc exam ranks. It shows calculator/web/lecture-retrieval permissions,
ordinary CHECK/review, original versus customized role instructions and exact
policy hash. Generated instruction text is never exported. A calculator tool
does not imply support for Stata or loading empirical dataset files.

Scope: Papers1,4,5,6,7,11,12,13,15,16,17,18,19 across six course groups.
All17 models with validated exam grades are retained. A missing model–run result
has an explicit empty score; finished experiments do not imply complete coverage.
The original six-model panel applies to practice; other exam models are marked
outside that panel. No additional experiments or provider requests are made.

Tables include original corrected/aligned baselines, current-model baselines,
historical harness ablations, all completed exam harnesses, verified recovery
overlays, initial/revised coaching, historical selection, fresh unused held-out,
held-out retry subsets, supplemental coaching recovery, and the separate Paper1
postsolve critique. Originals and supplements remain distinct. The retry subset
is not presented as a full six-case held-out score. No human-excluded Qwen pass
is loaded. Paper14 remains excluded; no source cleanup occurs.

Every displayed table has a CSV download for Excel/pandas import. Exports contain
only numeric aggregates, policy hashes, public model IDs and local run IDs.
Questions, question IDs, answers, references, rubrics, prompts and credentials
are never rendered or exported. Bind only to127.0.0.1.

Per-paper plots compare baseline against (a) the best observed exact policy and
(b) the three frozen policies. All bars within a plot use identical validated
model/question pairs and unchanged grading scales/baseline values. The latest
completed run per exact policy is retained, including regressions; no best rerun
or per-question score cherry-picking. Best observed is selected using exam results
and is exploratory, not held-out selection or adoption. Separate postsolve critique
and historical ablations are tabulated, not mixed into policy selection.

Paper means balance models equally. Course plots use models shared by all included
papers/series, equal paper weights within model and then equal model weights.
Coverage is shown; no common subset means unavailable. Different comparison panels
can use different subsets. Course best-observed combines paper-specific policies,
not one common course harness. Timing plots are omitted because historical
awake-only elapsed-time corrections are unavailable.

Artificial Analysis comes from the existing hash-verified dated local snapshot,
with match status and attribution; its public reference metrics remain separate
from local exam scores. Integrity failures suppress affected data and appear as
metadata warnings, without printing raw failures or private content.

Synthetic checks:

```bash
.venv/bin/python -m unittest tests.test_results_tables -v
```

## Harness × model matrices

Open <http://127.0.0.1:8773/model-matrices>. All thirteen paper matrices and six
course matrices appear on this one page, without paper/course/model selectors.
Every model stays visible. Each column spells out its frozen rank, permitted
tools, CHECK versus format/direct flow, active customized instructions and short
policy hash. Existing result-chart legends use these full names too.

The heatmap shows signed percentage-point gain over the matched baseline. The
adjacent numeric table and CSV include baseline/harness scores, matched question
counts and matched/required papers. Gray N/A is unknown, not a zero score. Course
scores require every retained paper in that course, with equal paper weights;
coverage can still be a subset of each paper's question units. Comparisons reuse
the verified common-cell frozen-rank view. They exclude in-progress runs and do
not merge separate data/OLS interventions into the frozen policies. Differences
between complete harnesses do not identify individual component causality.

Requires Streamlit 1.68 or later. Synthetic matrix checks:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -p test_harness_matrices.py -v
```
