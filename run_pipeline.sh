#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: ./run_pipeline.sh all [--skip-build] --run-id ID --paper N --models MODEL [--resume]
       ./run_pipeline.sh baseline [run_papers.py options]
       ./run_pipeline.sh harness [run_harness_matrix.py options]
       ./run_pipeline.sh cached-harness [run_cached_harness_matrix.py options]
Preview an explicit --question / --solution pair, or use --papers-file and --paper.
Add --run to make model calls; add --run --resume with unchanged options to resume.
harness runs the actual exam tool matrix in the GPU container after RAG generation.
cached-harness uses restored vectors, stops on missing caches; --preflight makes no model calls.
Example: ./run_pipeline.sh baseline --run-id example --paper 1 --models all
HELP
    exit 0
fi
MODE=$1; shift
[[ -x .venv/bin/python ]] || { echo 'Run ./setup.sh first.' >&2; exit 1; }
case "$MODE" in
    all) exec bash "$ROOT/prepare_rag.sh" all "$@" ;;
    baseline) exec .venv/bin/python scripts/run_papers.py "$@" ;;
    harness) exec bash "$ROOT/prepare_rag.sh" harness "$@" ;;
    cached-harness) exec .venv/bin/python scripts/run_cached_harness_matrix.py \
        --qdrant-url "${QDRANT_URL:-http://localhost:${QDRANT_PORT:-6335}}" "$@" ;;
    *) echo "Unknown pipeline: $MODE. Use --help." >&2; exit 2 ;;
esac
