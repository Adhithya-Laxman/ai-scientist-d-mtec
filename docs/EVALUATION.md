# Evaluation and reproducibility (track 3)

Evaluator for the hybrid harness. It takes the results (attempts) of one harness version and, optionally, a reference version. It reports:
- **Quality:** score per question (0–1), balanced so each task family and each model counts equally.
- **Comparison:** candidate minus reference on matched pairs only (same model, question and seed, graded in both). Includes a 95% bootstrap interval (resampling models) and wins/losses/ties, per family and per model.
- **Coverage:** graded / total, and how many failed for each reason.
- **Cost:** requests, tokens and seconds per stage (prep, draft, check, review, retry).
- **Review effect:** answers the review turned wrong→right and right→wrong.
- **Overfitting:** score on the search split vs validation vs test.
- **Leak check:** validation/test questions that the optimizer saw (must be none).

No model calls and no exam data. Development uses invented data (`fake.py`).

## Files
- `src/ai_scientist_eval/schema.py`: shared record formats (Policy, Attempt) and JSON Lines load/save with validation.
- `src/ai_scientist_eval/fake.py`: invented attempts with known effects, failures, zeros and review behaviour.
- `src/ai_scientist_eval/metrics.py`: `evaluate`, `compare`, `leak_check`.
- `src/ai_scientist_eval/from_results.py`: turns finished matrix runs into per-question attempts (read-only).
- `src/ai_scientist_eval/report.py`: one self-contained HTML report with charts.
- `tests/test_evaluator.py`, `tests/test_from_results.py`, `tests/test_report.py`.

## Use
```bash
export PYTHONPATH=src
python3 -m unittest discover -s tests          # run the tests
python3 -m ai_scientist_eval fake fake-data    # write baseline / c3 / c3-review fake results
python3 -m ai_scientist_eval evaluate fake-data/c3-review.jsonl --reference fake-data/baseline.jsonl
```
Only the Python standard library is needed. Outputs go under `results/`, which is not committed.

## Rules it follows
- Compare only matched pairs. Graded zeros count.
- Ungraded answers are left out of scores but counted in coverage.
- A file holds one policy. Mixing policies is refused.
- Answer text is never stored, only a path to the private answer file.

## Real results (read-only)
```bash
python3 -m ai_scientist_eval.from_results results results/eval/real-data
python3 -m ai_scientist_eval evaluate results/eval/real-data/c3-branch.jsonl --reference results/eval/real-data/baseline.jsonl
python3 -m ai_scientist_eval.report results/eval/report.html results/eval/real-data/baseline.jsonl results/eval/real-data/c3-branch.jsonl --provenance results/eval/real-data/provenance.json
```
- It reads the finished `final-c3-calc-web-rag-r1-paper*` matrix runs and their frozen baselines, and writes per-question attempts plus `provenance.json`. Provenance holds the code hash, the baseline run and whether the rubric fingerprints match.
- Only numbers are read. Answer and grader text are not.
- A model that was not graded on a paper becomes failed attempts for every question of that paper. That is how the final run was graded.

## Next
- Synthetic task families with known answers for the optimizer (search / validation / test split).
