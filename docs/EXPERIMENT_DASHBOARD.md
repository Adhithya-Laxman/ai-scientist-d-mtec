# Local experiment dashboard

> **Retired launcher notice:** `scripts/experiment_dashboard.py` and port `8772` have
> been retired. Use the sole maintained dashboard in `dashboard/app.py` on port
> `8773` (full guide: [RETAINED_RESULTS_DASHBOARD.md](RETAINED_RESULTS_DASHBOARD.md)):

```bash
.venv/bin/python -m pip install -e '.[dashboard]'
.venv/bin/python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8773 --server.headless true --browser.gatherUsageStats false
```

Open <http://127.0.0.1:8773/>.
It reads local numeric checkpoints and performs no model calls or worker mutations.
The separate run monitor remains responsible for periodic reporting.

The held-out/exam view aligns exact frozen policies and shared models. It uses
completed original held-out rosters, not incomplete retry supplements. Exam scores
are recomputed from the hash-pinned sources indexed by the saved comparison report.
Missing grades and denominators stay unknown. Liveness uses PID plus start ticks;
saved outcomes, including cached outcomes after restart, determine progress.

Do not bind the dashboard to an external interface. Private source documents,
answers, prompts, rubrics and credentials are never displayed or downloadable.
CSV downloads contain only the displayed numeric comparisons and harness labels.

The default Course comparisons tab shows all six course groups and independent
top-three coaching, held-out and actual-exam rankings. The held-out selector keeps
fresh unused practice separate from historical selection. Coaching rankings use
completed archive evaluations and the preserved parallel-initial outcomes; an
unfinished course is labelled provisional. The same-policy matrix uses full policy
hashes rather than tool names to match stages.

Actual course rankings retain the latest completed run per exact policy/paper,
including regressions, and restrict to papers, models and graded cells shared by
all compared policies. Within each model, shared exam papers have equal weight;
models then have equal weight. The UI reports the retained coverage and warns for
fewer than three models. Individual resource snapshots can differ across runs.

Baseline vs harness shows the frozen-three paper comparisons with percentage-point
deltas. All harness runs preserves every completed pilot and lets users select
individual runs for a comparison on exactly the same cells. Missing comparisons
are unknown, not zero; nothing is selected or adopted for future evaluation.
