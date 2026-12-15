# Practice Coach run and recovery

Saved coaching and exam outcomes can be inspected locally on the maintained
results dashboard (`dashboard/app.py` at <http://127.0.0.1:8773/>; see
[RETAINED_RESULTS_DASHBOARD.md](RETAINED_RESULTS_DASHBOARD.md)). A running
dashboard only displays saved checkpoints and does not imply that a worker is
currently running.

```mermaid
flowchart TD
    A[Freeze code, identities, inputs, budgets] --> B[Verify models, resources, storage and launch proof]
    B --> C[Prepare each course: 12 synthetic questions]
    C --> C1[(Save each draft, key decision and accepted question)]
    C1 --> D[Approve the complete suite and freeze course specification]
    D --> D1[(Save suite validation, cases and course spec)]
    D1 --> E[Initial coaching: 6 questions x 6 models per workflow]
    E --> E1[(Save every model/question outcome)]
    E1 --> F[One consolidated coach proposal per workflow]
    F --> F1[(Save full history, projected packet and proposal)]
    F1 --> G{Instructions changed?}
    G -- Yes --> H[One 36-outcome recheck; accept only a strict gain]
    G -- No --> I[(Save incumbent and workflow decision)]
    H --> I
    I --> J{All 16 workflows finished?}
    J -- No --> E
    J -- Yes --> K[Freeze all candidates; evaluate held-out six questions]
    K --> K1[(Save every selection outcome and full ranking)]
    K1 --> L[(Freeze three distinct eligible tool subsets)]
    L --> M[Prepare the course's next paper and pinned retrieval]
    M --> M1[(Save shared paper resources and pilot configuration)]
    M1 --> N[Solve with each selected workflow and original eligible models]
    N --> N1[(Save native request journals and solver outputs)]
    N1 --> O[Grade each model/question against the frozen guide]
    O --> O1[(Save each validated grade, identity and timestamp)]
    O1 --> P[(Save pilot completion, accounting and report)]
    P --> Q{More papers in this course?}
    Q -- Yes --> M
    Q -- No --> R{More courses?}
    R -- Yes --> C
    R -- No --> S[(Save study completion and report)]
```

There are 16 workflows when context is available: eight tool subsets, each
with review off/on. Without context there are eight workflows. Each initial,
edited or selection pass has 36 model/question outcomes. Preparation can run
concurrently; course search and papers follow the frozen order. The paper groups
are Course 1: 1; Course 2: 3–5; Course 3: 6–8; Course 4: 19–20.

| Checkpoint | Durable records | Resume behavior |
|---|---|---|
| Execution admission | `freeze.json`, launch gates, `resume-episodes/*/{attempt,proof,previous-status}.json` | Verify code/input hashes, exact dead predecessor and no overlap; consume a new launch episode. |
| Question preparation | `generation/*/draft-version-*.json`, key checks, `accepted.json`; separately versioned repair drafts and approvals | Reuse validated questions and spent semantic versions; never regenerate the complete suite merely because one slot failed. |
| Suite approval | `suite-validation/{request,validation}.json`, `course-spec.json`, `cases-private.json`, repair adoption proofs | Use exactly the approved cases, resources, runtime and scorer identities. |
| Practice outcome | `courses/*/evaluations/*/config.json` and `*/result.json` | Reuse each completed model/question slot, including genuine zeros and failures. |
| Coach proposal | `history.json`, `packet.json`, native call records and optimizer `proposals/*.json` | Retain all coaching evidence, proposal identity and original remaining attempts. |
| Workflow decision | Course optimizer `archive.json` and evaluation records | Resume the unfinished workflow; preserve accepted/rejected edit decisions. |
| Held-out selection | `selection_policies` in the archive, selection evaluations, `shortlist.json` | Keep policies frozen. Exam grades cannot alter the ranking. |
| Paper preparation | `paper-resources/*`, pilot `config.json` | Reuse pinned shared retrieval and the same selected policies. |
| Provider call | Native `pipe-*` request journals, attempt guards, outputs and content-addressed payload references | Reuse successful caches. Interrupted/unknown admitted starts remain spent unless recovery proves a permitted remaining attempt. |
| Exam grade | `units/*/{identity,validated-grade,validated-at}.json` | Reuse individual accepted grades instead of rerunning a completed paper. |
| Completion/accounting | Pilot/study `completion.json`, `summary.json`, append-only accounting | Verify persisted completion; a healthy process or HTTP response is insufficient. |

```mermaid
flowchart LR
    X[Interruption] --> D[Prove exact old worker dead]
    D --> V[Verify saved hashes, source lineage and spent allowances]
    V --> C{Code changed?}
    C -- No --> R[Guarded resume with same frozen runtime]
    C -- Yes --> F[Freeze a compatible continuation; pass host and exact-image tests]
    F --> R
    R --> U[Reuse completed work; continue unfinished checkpoints]
```

Checkpointing protects published local work. It cannot guarantee recovery of a
provider response lost before publication, prevent disk failure, or make an
unknown request safe to replay. Do not delete mismatching checkpoints or reset
attempt counters to make a resume pass.

The dashboard's coaching percentage counts workflows whose coaching decision
is finished. Initial-outcome percentage is shown separately. Remaining outcomes
before a course's pilot include initial coaching, known rechecks and held-out
selection; additional instruction rechecks make the total conditional. Outcome
counts are not HTTP-call counts or time estimates. Leaders require complete
six-model passes; provisional coaching leaders are not the final pilot shortlist.

For eventual result reporting, apply awake-only elapsed time consistently to
baseline and harness runs, excluding only system-confirmed suspend intervals.
Keep that measure separate from provider latency and uncorrected raw timing.
