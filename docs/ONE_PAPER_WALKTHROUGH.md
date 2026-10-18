# One-paper interactive walkthrough

From the project checkout, run `bash scripts/run_paper.sh`.

Approval gates require `y`; `n` or Enter stops and preserves completed stages.
In ordinary path/model prompts, Enter accepts the displayed default. Review real
papers and enter real rubrics locally yourself; do not paste them into a chat.

## Numbered model menu

Enter numbers/keys separated by spaces or commas: `1`, `1, 4`,
`qwen3-8b, gemma4-31b`, or `all`. Trailing commas are accepted.

1. `qwen3-8b`
2. `qwen3.8-27b`
3. `gemma4-e4b`
4. `gemma4-31b`
5. `kimi-k2.7-code`
6. `nemotron3-super`
7. `apertus-70b-2509`
8. `apertus-8b-2509`
9. `apertus-v1.5-70b`
10. `apertus-v1.5-70b-thinking`
11. `apertus-v1.5-8b`
12. `apertus-v1.5-8b-thinking`
13. `glm-5.2`
14. `glm-5.3`
15. `apertus-meditronfo`
16. `meditron3-70b`
17. `meditron-chuv-dpo`
18. `qwen3.5-397b`
19. `qwen3.6-35b`
20. `deepseek-v4.1-flash`
21. `medgemma-27b-text`
22. `mistral-small-3.2`
23. `gpt-oss-120b`
24. `glm-5.3-flash`

Models **1, 2 and 3** have automatic deployment/tokenizer setup. Models **2 and
3** additionally pass local generated-image counting checks with the `vision`
dependencies installed. Model 1 remains **text only**; only its earlier synthetic
full-cycle test used live inference. The other 21 profiles remain unverified.
See the [complete image-support and readiness table](MODEL_LIMITS.md).

For your next visual-paper test, start a fresh session, select **2**, and use
`data/deployment_limits.all.json`. Create that file first with:

```bash
.venv/bin/ai-scientist setup --models all --output data/deployment_limits.all.json
```

Setup preserves existing files. The current workspace already has this file
and the matching processor assets. Qwen3.8-27B has a verified 262,144-token
deployment context; its output allowance is the remaining context after exact
input counting. A paper that exceeds the context is blocked without truncation.

## What to enter at each stage

### 1. Select the paper and settings

| Prompt | Entry |
|---|---|
| Continue with this stage? | `y` |
| Question-only PDF/DOCX path | Your file inside `data/organized/questions/`; absolute or relative, quoted or unquoted. |
| Model numbers/keys | `2` for Qwen3.8-27B with images; `3` for Gemma 4 E4B. |
| Verified limits JSON path | `data/deployment_limits.all.json`. |
| Create missing limits/assets? (only when absent) | `y` to verify public settings and download tokenizer/processor files only. |
| Toolkit checkout path | **Enter** for `../command_line_scoring`. |

Setup does not parse a paper or upload it. It checks the exact deployment,
reviewed upstream revision and generation settings. Changed/unknown settings
block setup. Existing limits and evidence files are preserved.

### 2. Prepare and approve locally

Enter `y` to prepare. Open the original and the printed prepared folder locally.
Answer `y` to question-only approval after checking for answers, rubrics and
answer-bearing annotations. If conversion is flagged, inspect all required
content and answer the additional fidelity question. Answer `n` if a check fails.

### 3. Classify question types

Enter `y` for the stage; use `2` for the classifier (or **Enter** if it defaults
to `qwen3.8-27b`). The next `y`
authorizes sending the approved paper and fixed type list to Swiss AI. Enter
the API key at the hidden prompt if it is not already in the process environment.
The wizard does not read `.env` automatically.

Check IDs/types against the paper. Resolve flagged units using the 1-8 type
menu. Answer `n` to correcting/adding/removing units if the inventory is correct;
answer `y` to make local corrections. Approve the complete map with `y` after
review. The classifier proposes identities/types, never points or rubric rules.

### 4. Enter and freeze your own rubric

Enter `y` and a marking title. For each detected type, provide:

1. Default maximum points, as a positive number.
2. Policy number: `1` all-or-nothing, `2` fixed increments, `3` explicit allowed
   scores, or `4` continuous partial credit.
3. For `2`, the point increment (e.g. `0.5`), which must divide the maximum.
   For `3`, the number of allowed scores, then each score in ascending order,
   including zero and the maximum.
4. Your local written rule/key/tolerance, then `y` to accept the policy.

At "Use these per-type maxima for every mapped unit?", enter `y` only when they
are correct for every unit. Enter `n` for different weights, then type each
unit's maximum. A changed maximum may ask you to choose its policy again.
Check the printed total and enter `y` to freeze. All rules stay local and never
reach any model. Negative marks are not supported by this toolkit.

### 5. Generate the whole-paper answer

Enter `y` for the stage and `y` at the explicit upload question. Hidden key entry
is requested again if the key is not in this new process's environment; keys are
never persisted. An existing run asks separately before resuming. Let the run
finish; the console reports status without answer text.

### 6. Export anonymous answers

Enter `y`. The printed `RawExams/` folder contains anonymous answer PDFs.
Original Markdown and raw API responses remain preserved locally.

### 7. Enter numeric human marks

Enter `y`. Open each printed PDF and its exact Markdown locally; confirm faithful
rendering with `y`. Enter an awarded number and a short, nonempty explanation
for every criterion. Scores outside your range/grid are rejected. These are
human marks; the model does not grade itself.

Answer `n` to further human review when no issue remains; otherwise enter `y`
and the reason. Enter `y` to save the marks. Repeat for each model submission.
Saved submissions survive stopping and continuing later.

### 8. Compile

Enter `y`. Final files are in `results/<session-id>-scores/`:

- `benchmark_scores.csv`: human marks joined to paper/model/run/strategy.
- `ai_grades.csv` and `ai_grades.xlsx`: toolkit-compatible grades and totals.
- `coverage.csv`, review exports, validated JSON and provenance.

Continue a stopped workflow with its printed session path:

```bash
bash scripts/run_paper.sh --session results/wizard-REPLACE_WITH_PRINTED_ID.json
```

Use a fresh session after changing an original, approved map or frozen rubric.
Unsupported/failed jobs remain separate coverage outcomes, never invented zeros.
