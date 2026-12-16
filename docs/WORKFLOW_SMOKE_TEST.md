# Workflow smoke test — 15 December 2026

These checks used an invented, one-question Accounting PDF, a separate solution
and supplied rubric, and a short invented course-note PDF. No real dataset was
read or used. The solver, preparation author and judge used Qwen3.8-27B; this
tests functionality, not independent grading accuracy or benchmark quality.

## Live checks

| Step | Observed result |
|---|---|
| `setup.sh --check` | Existing installed software/toolkit accepted; no model calls |
| Baseline | One question solved, graded and reported; terminal complete |
| New library generation | One course and one question paper complete; zero failed items; text and local visual embeddings generated |
| Harness exam conditions | No-tools, calculator and web conditions completed and graded; RAG and all-tools conditions completed with matching course evidence |
| Retrieval | One matched course chunk, zero retrieval fallbacks on the corrected course-folder test |
| Bundle export/restore | Four collections and five points exported and restored; restore reported zero model calls |
| CPU cache-only preflight | All required query/course caches ready; no credentials configured during restoration/preflight |
| CPU cached exam | One RAG question completed and graded; one retrieval-cache hit and zero embedding batch starts |
| Preservation | Restored baseline grade bytes matched the export by SHA-256 |

The initial root-level question example produced course `unassigned`, so RAG was
unavailable. That negative result was preserved. The README now uses matching
course subfolders; a separate synthetic run verified actual retrieval. No grades
were selected by score or adopted into benchmark results.

The cache-only trial also exposed an unnecessary visual-query requirement for
text-only course retrieval. A failing synthetic regression preceded the fix.
Preflight now verifies required text queries and visual queries only when the
course needs them; missing required caches still block execution.

## Fast automated checks

70 targeted synthetic tests passed, including shell argument/exit-code routing,
help without side effects, setup preservation, vector-cache identity/gap checks,
snapshot transfer, evaluator/reporting, and the existing course controller's
coaching → selection → selected exam execution/resume sequence.

## Limits

- The full fixed multi-model course-coaching study was **not run live**. It needs
  the approved version-two study manifest and frozen source mapping; one dummy
  exam question cannot substitute for that protocol. Its orchestration was
  exercised through synthetic callbacks.
- The smoke checkout reused installed native dependencies. Its GPU image used
  an existing CUDA dependency image with the current source copied in. A full
  clean-machine dependency/image download was not verified.
- Original data was untouched. Only the smoke test's own Qdrant containers were
  stopped; their volumes, embeddings, reports and native outcomes were retained.
  The disposable public encoder download cache was removed after testing to
  return disk space; repeating uncached visual encoding will download it again.
- These manual live checks are not part of the default unit suite and do not
  certify future provider/model availability.
