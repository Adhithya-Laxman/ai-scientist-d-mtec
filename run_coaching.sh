#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: ./run_coaching.sh --from-run BASELINE --paper 1 --run-id ID [--resume]
   or: ./run_coaching.sh --manifest APPROVED_MANIFEST --run-id ID [--resume]
Single-paper mode reuses the baseline cohort for exams and the six-family panel for practice.
Optional: --topics "topic one" "topic two"; --rag-index existing/approved/index.json.
Runs the existing scoped controller: practice coaching, frozen selection, then actual exam pilots.
The approved version-two manifest must pin prepared baselines, course blueprints,
models, resources and the source mapping. organized/ alone is not a study manifest.
Uses the controller's fixed three-key profile; it does not tune execution budgets.
Resume with the same baseline/manifest, run ID, code and flags. Do not launch exams a second time.
HELP
    exit 0
fi
MANIFEST=
FROM_RUN=
PREVIOUS=
for ARG in "$@"; do
    if [[ $PREVIOUS == --manifest ]]; then MANIFEST=$ARG; fi
    if [[ $PREVIOUS == --from-run ]]; then FROM_RUN=$ARG; fi
    PREVIOUS=$ARG
done
[[ -n $FROM_RUN || ( -n $MANIFEST && -f $MANIFEST ) ]] || { echo 'Supply --manifest with an existing approved study file; see --help.' >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo 'Run ./setup.sh first.' >&2; exit 1; }
exec .venv/bin/python -m ai_scientist_harness.optimizer_course_command --repo "$ROOT" "$@"
