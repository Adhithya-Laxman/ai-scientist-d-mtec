# Harness c3 (final harness for the matrix runs)

Branch `harness-c3`, on top of `main` of 11 Nov 2026. All four matrix conditions (`calc+web+rag`, `rag`, `calc`,
`web`) use it automatically through `scripts/run_cached_harness_matrix.py`. Nothing in grading, rubrics, baselines,
RAG retrieval or the runner changed.

## What changed, and why
Found by reading traces, grader notes and answers of earlier runs, then tested one change at a time on a small
development set (papers 15, 16, 19; 5 models; calc+web+rag) and confirmed on papers never used for tuning.

| Change | Problem it fixes | Code |
|---|---|---|
| Label outline | Rubric labels (e.g. `Q1`, `OQ2e`) are not printed in the paper; models answered the wrong question. The prompt lists all labels in paper order with their answer types. | `prompts.OUTLINE`, `graph.py`, `stage.py` |
| Whole paper for short papers (up to 6 pages) | The page map sometimes misses pages that a question needs (shared tables, earlier parts). | `stage.FULL_PAPER_PAGES` |
| Problem pages for longer papers | A later part (`Q1c`, `P2Q4b`, `OQ1_a`) also gets the pages of earlier parts of the same problem. | `stage._with_problem_pages` |
| Type-specific answer example | The format example `"final_answer":"B"` was copied as the answer to open questions (17% of open answers). | `prompts.ANSWER_EXAMPLES` |
| Drawing instruction | Plot questions: describe the figure in words (axes, curves, key points). | `prompts.SCOPE` |
| Retry of empty or cut-off replies | One empty reply leaves the whole paper ungraded. One more request asking for a short, finished answer. | `stage._Calls._complete` |
| Question first-words | The solver is told: "Q3b is the question that begins '(b) How is national saving defined?'". The author model quotes the first printed words of every question once per paper; quotes are accepted only if found in the paper text in label order. Cached in `data/cache/question_locators/`. | `stage._question_locators`, `prompts.QUESTION_LOCATOR` |
| Figure descriptions | Models that cannot read images get only page text, which has no figures. The author model (qwen3.8-27b) describes every printed figure once per paper (no solving); text-only models get the descriptions. Cached in `data/cache/figure_descriptions/`. | `stage._figure_descriptions`, `prompts.FIGURE_DESCRIPTIONS` |
| Request image store | Request logs saved the page images in every attempt, twice (tens of GB). Images are now stored once under `results/request_images/`; logs keep their hash; `read_json` restores them. | `storage.compact_images`, `results.py` |
| `--models` option | Run a subset of the cohort, e.g. for quick tests. Default `all`, unchanged. | `scripts/run_cached_harness_matrix.py` |
| Mac Chrome path | Submission PDFs on macOS. | `submission_pdf.py` |

Extra cost per paper: two calls of the author model (quotes, figure descriptions); one extra call per empty reply.

## Results (paired with the frozen baseline, same model and paper, calc+web+rag)
- Development set, 5 models x papers 15, 16, 19: starting harness +10.3 points; final c3 +19.2.
- Papers never used for tuning, 5 models x papers 13, 17, 18: **+12.6 points** (standard error 3.4), 14 of 15 graded, 10 better / 1 worse.
- Full run, all 28 models, paper 13: 18 of 28 graded, **+9.5 points** (standard error 3.2), 11 better / 2 worse.

## How to run your papers
Same as before (see `docs/TEAM_HANDOFF.md`): restore the snapshot, start Qdrant, then per paper and condition a first
pass and a recovery pass. Use a new run ID for the recovery; `--resume` alone does not retry failed results.

```bash
P=results/diagnostics/team-handoff-plan.json
.venv/bin/python scripts/run_cached_harness_matrix.py --plan $P --global-papers 8 --run-id final-c3-calc-web-rag \
  --combinations calc+web+rag --api-key-count 1 --qdrant-url http://localhost:6333
.venv/bin/python scripts/run_cached_harness_matrix.py --plan $P --global-papers 8 --run-id final-c3-calc-web-rag-r1 \
  --combinations calc+web+rag --api-key-count 1 --qdrant-url http://localhost:6333 \
  --recover-from final-c3-calc-web-rag-paper8
```
Repeat with `rag`, `calc`, `web`. Check before a long run that the grader (qwen3.8-27b) answers; its endpoint was
down for several hours on 16 and 17 Nov. If a shell has an old `SWISSAI_RESEARCH_API_KEY` exported, it is used
instead of `.env`; `unset` it first.

## Known limits
- Numeric criteria with the exact check give near-zero credit, often for correct answers (several numbers expected
  but one `final_answer`; fraction vs percent; missing unit). Affects baseline and harness alike. Needs a team decision.
- Five cohort models are unreachable (tokenizer 503/404 or connection errors); report them separately.
- gemma4-31b and the small Apertus models often ignore the answer format.
