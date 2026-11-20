# Paper review: a bounded hybrid for the D-MTEC harness

Reviewed 2026-11-20. Research only: public primary papers and author sources; no provider/model calls, private datasets, benchmark results, prompts, rubrics, or credentials were read. Local implementation facts below come from the coordinating agent's source inspection. No active run was changed.

The supplied [ADAS OpenReview forum](https://openreview.net/forum?id=t9U3LW7JVX) and its PDF endpoint returned browser verification. The authors' full arXiv paper was read instead; OpenReview reviews/discussion were not accessible.

**Assessment:** a hybrid is worth a controlled experiment. The papers support searching reusable prompts/workflows and spending bounded inference compute on checking, but do not establish a gain on this harness. Start with existing C3 and checking machinery, with synthetic-only development feedback; treat unrestricted agent evolution and recursive execution as later experiments.

## Verified papers and evidence

### ADAS / Meta Agent Search

Shengran Hu, Cong Lu, Jeff Clune, **Automated Design of Agentic Systems** (2024; reviewed arXiv v2, 2 March 2025). ADAS names a research area; Meta Agent Search is this paper's algorithm. A meta-agent writes a Python `forward` function, conditions on an archive of designs and scores, evaluates candidates on validation tasks, and adds discoveries to the archive. Novelty reflection and error-repair steps operate during this development search. The agent's runtime workflow can itself contain reflection or ensembles, but searching that workflow is a separate outer process. Sections 4.2–4.3 report domain/model transfer; Section 6 explicitly leaves multi-objective cost optimization to future work. Transfer therefore motivates testing here, not assuming equal-budget improvement. [Paper, §§2–4,6](https://arxiv.org/html/2408.08435v2).

**Useful adaptation:** search a small allowed set of prompt/workflow edits, seeded by our existing harness, rather than adopting a new agent framework.

### ProTeGi

Reid Pryzant, Dan Iter, Jerry Li, Yin Tat Lee, Chenguang Zhu, Michael Zeng, **Automatic Prompt Optimization with “Gradient Descent” and Beam Search**, EMNLP 2023, pp.7957–7968 (ACL metadata shortens Yin Tat Lee to Yin Lee). ProTeGi means Prompt Optimization with Textual Gradients. It collects errors against labeled training examples, asks an LLM to describe prompt flaws, edits prompts, expands with paraphrases, and uses beam search plus bandit selection. This is supervised development-time prompt optimization, not gold-free answer refinement. The original evaluation covers four classification tasks; learning curves can peak after about three steps, with overfitting/local-optimum concerns. [Bibliography](https://aclanthology.org/2023.emnlp-main.494/), [full paper, §§2–3](https://arxiv.org/html/2305.03495v2).

**Useful adaptation:** error-driven synthetic prompt edits with a small candidate beam and independent validation; its classification gains are not a forecast for exam reasoning.

### TextGrad

Mert Yuksekgonul, Federico Bianchi, Joseph Boen, Sheng Liu, Zhi Huang, Carlos Guestrin, James Zou, **TextGrad: Automatic “Differentiation” via Text** (2024), arXiv:2406.07496. It propagates natural-language feedback through a computation graph and edits selected variables. Its test-time solution optimization critiques the question/current answer without gold; its prompt optimization instead uses ground-truth evaluation and train/validation splits. GPQA Diamond is **51.0% → 55.0%: +4 percentage points, approximately +7.84% relative**, not evidence of a 4–8-point range. The experiment uses three updates, majority voting across solutions, and three model calls per update, beyond initial generation. A single critic/refine loop is consequently a cheaper adaptation, not a reproduction. [Paper, §§2,3.2–3.3, Appendix D.1](https://arxiv.org/html/2406.07496v1).

The later Nature publication is titled **Optimizing generative AI by backpropagating language model feedback** (2025), with Pan Lu added to the author list; the numerical claim above is pinned to the original preprint. [Publication record](https://www.nature.com/articles/s41586-025-08661-4).

### Meta-Harness

Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, Chelsea Finn, **Meta-Harness: End-to-End Optimization of Model Harnesses** (2026), arXiv:2603.28052v1. Identity is verified. A coding-agent proposer selectively reads archived code, scores, and raw execution traces, then changes harness programs around a frozen model. Section 3 separates search feedback from final test evaluation; Table 3 supports the value of raw traces. Math retrieval gains average **+4.7 points over no retrieval**, but **+1.3 over BM25** (38.8 vs37.5), using a large solved-problem corpus. This cannot be copied into lecture-only RAG without changing the condition. TerminalBench-2 search and evaluation explicitly use the same 89 tasks, so those results are benchmark discovery evidence rather than an independent generalization test. [Paper, §§3–4, Tables 3,6](https://arxiv.org/html/2603.28052v1), [author project](https://yoonholee.com/meta-harness/).

**Useful adaptation:** retain queryable synthetic traces and compare edits across history. Privacy-limited error categories alone are a constrained adaptation, not evidence of full Meta-Harness equivalence.

### What the “6×” claim actually means

Meta-Harness's introduction cites Muxin Tian et al., **SWE-Bench Mobile: Can Large Language Model Agents Develop Industry-Level Mobile Applications?** (2026), arXiv:2602.09540. That paper compares Opus 4.5 in Cursor (**12%**) and OpenCode (**2%**) over 50 tasks: six versus one solved, a **10-point absolute difference**. Observed cost/time also differ. It demonstrates sensitivity to complete agent implementations, not a sixfold benefit produced by Meta-Harness, nor a controlled promise for our workload. [Primary paper, §§3.1–3.6, Appendix B.1](https://arxiv.org/html/2602.09540v1).

### RLM is a different inference mechanism

Alex L. Zhang, Tim Kraska, Omar Khattab, **Recursive Language Models**, arXiv:2512.24601 (2025; reviewed v3, 11 May 2026). An RLM stores the prompt in an external REPL, manipulates it programmatically, and invokes recursive subcalls over transformed snippets. It addresses long-context processing; it is not the same algorithm as TextGrad's textual feedback optimization. The current version also explores post-training an RLM. Limitations include uncontrolled subcall cost and complex execution; cost/runtime tails can be large. [Paper, §§2–3,7, Appendix F.2](https://arxiv.org/html/2512.24601v3).

**Design inference:** defer RLM until permitted-context access or context length is demonstrated to be the bottleneck; a calculator and bounded critic require substantially less machinery.

## Fit to the present implementation

Source inspection supplied by the coordinating agent distinguishes C3's question locators, page policy, and typed output instructions from automated search. The graph already exposes `check`, `explicit_checks`, and `max_revisions`; harness-v2 already has deterministic checks and bounded revision.

The refresh controller constructs `Variant(..., check=False)`. Its direct final adapter requests prose/Markdown, and non-direct `final()` retains the previous text instead of executing CHECK/FORMAT instructions. Simply setting `check=True` would therefore not implement the proposed critic. Format failures as the cause of low scores remain unverified. [Controller construction](/home/adhithya-laxman/DS_LAB/ai-scientist-d-mtec/src/ai_scientist_harness/benchmark_refresh.py:448), [calls adapter](/home/adhithya-laxman/DS_LAB/ai-scientist-d-mtec/src/ai_scientist_harness/benchmark_refresh.py:171).

## Recommended local hybrid — proposal, not implemented

1. **Freeze the comparison.** Preserve existing runs. Give any hybrid a separate experiment identity and frozen code, prompts, model configuration, input construction, and budget policy.
2. **Keep C3 fixed.** First wire its actual input construction into the experimental controller. Preserve permitted lecture retrieval and output contracts; changing retrieval corpus or answer format creates another condition.
3. **Search only on synthetic tasks.** Separate synthetic search, validation, and untouched test families. Permit a small number of role-prompt, decomposition/order, or routing edits. Freeze the scorer, data boundary, calculator, and budget enforcement. Full searchable traces may contain synthetic material only. Synthetic success does not establish semantic transfer to protected exams.
4. **Use existing inner checks.** Validate required structure and recompute explicitly specified arithmetic/units with deterministic tooling. These establish local consistency, not conceptual correctness. Optionally allow one critic/refine pass, seeing only permitted question/context, draft, and check findings. Reuse the graph interface, but implement the refresh adapter's actual CHECK execution and stage accounting first.
5. **Use a shared learned policy first.** Keep it identical across models for model comparisons. Model-specific optimized policies can be evaluated later under separately labeled conditions.

## Evaluation, privacy, and stopping

Measure staged controls: current frozen refresh; C3 alone; C3 plus deterministic checks; that condition plus one critic. Then compare synthetic-selected prompts/workflows with the corresponding unoptimized conditions, both with and without critic. This separates input construction, tooling, refinement, and outer-search effects.

Predeclare the new experiment's resource envelope across every stage, including retries, checking, and finalization; do not change the existing run's allowances. Use the shared runner, durable journals, global quotas, and bounded transport policy for every new role. Report realized spend and quality–cost curves; equal call counts do not equal equal compute. Report one-time search/preparation costs separately and show any amortization assumption. Keep all timeouts, malformed outputs, missing answers, and deployment skips in full-roster coverage accounting. For paired scores, use each reference's exact matched validated cohort, excluding missing/quarantined cells from both sides while retaining genuine graded zeros and losses. Report cell/model counts and equal question/course/model weighting separately from coverage. Track paired wins/losses, uncertainty across tasks/seeds, and critic-induced correct-to-wrong changes. Preserve raw timestamps; apply only confirmed suspend intervals to awake elapsed, separately from provider latency.

Use a frozen independent evaluation boundary. Never feed held-out answers, rubrics, grades, or `is_correct` results to search or the inner critic. Gold-based early stopping leaks evaluation information; a self-reported `is_correct` can stop confidently on a wrong answer. Stop at the fixed pass/budget limit or a narrowly defined deterministic validation condition, while preserving its limitations.

Historical exam traces remain protected: questions can appear inside prompts, model responses, tool arguments, retrievals, and rubric feedback. Do not expose their archive to a proposer. Sanitized metadata must not reconstruct those contents. No improvement estimate for this harness is established by this review.

Papers whose outcomes have already informed development are development evidence. A final generalization claim requires untouched exam/problem families, with duplicates and close variants grouped together; a new question-level split of an already inspected paper does not recreate that boundary. Synthetic testing can establish implementation behavior and synthetic-task performance, but not exam-score improvement.
