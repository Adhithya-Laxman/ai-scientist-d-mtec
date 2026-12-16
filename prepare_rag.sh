#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
if [[ $# == 0 || ${1:-} == --help || ${2:-} == --help ]]; then
    cat <<'HELP'
Usage:
  ./run_pipeline.sh all [--skip-build] --run-id ID --paper N --models MODEL [--resume]
  ./prepare_rag.sh generate [--skip-build] --run-id ID [prepare_rag_library.py options]
  ./prepare_rag.sh reuse --archive /path/to/submitted-bundle.zip
  ./prepare_rag.sh harness [run_harness_matrix.py options]
generate: build the GPU image, start private Qdrant, embed course materials and papers.
--skip-build reuses an already built image matching this source/dependency revision.
reuse: restore a full verified handoff on CPU; no model calls or embedding rebuild.
harness: run exam tool conditions in the GPU container after generation.
Docker projects/images/volumes are isolated by checkout path. No down/prune commands.
DMTEC_DOCKER_CONTEXT defaults to default; QDRANT_PORT defaults to 6335 for reuse.
HELP
    exit 0
fi
MODE=$1; shift
SKIP_BUILD=false
if [[ ( $MODE == generate || $MODE == all ) && ${1:-} == --skip-build ]]; then SKIP_BUILD=true; shift; fi
case "$MODE" in
    generate|harness|all) ;;
    reuse)
        [[ $# == 2 && $1 == --archive && -f $2 ]] || {
            echo 'Supply an existing archive: ./prepare_rag.sh reuse --archive PATH' >&2; exit 2;
        }
        ARCHIVE=$2
        [[ -x .venv/bin/python ]] || { echo 'Run ./setup.sh first.' >&2; exit 1; } ;;
    *) echo 'Unknown RAG mode; use --help.' >&2; exit 2 ;;
esac
if [[ $MODE == harness ]]; then
    PARENTS=()
    READ_PARENTS=false
    for ARG in "$@"; do
        case "$ARG" in
            --from-runs|--from-run) READ_PARENTS=true ;;
            --from-runs=*|--from-run=*) PARENTS+=("${ARG#*=}"); READ_PARENTS=true ;;
            --*) READ_PARENTS=false ;;
            *) if "$READ_PARENTS"; then PARENTS+=("$ARG"); fi ;;
        esac
    done
    [[ ${#PARENTS[@]} -gt 0 ]] || { echo 'Supply --from-runs with an existing baseline ID.' >&2; exit 2; }
    for PARENT in "${PARENTS[@]}"; do
        [[ $PARENT =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo 'Invalid baseline run ID.' >&2; exit 2; }
        for NAME in config.json scores.csv; do
            FILE="results/pipelines/$PARENT/$NAME"
            [[ -f $FILE ]] || {
                echo "Missing baseline artifact: $FILE. Finish/resume that baseline in this checkout before running the harness." >&2
                exit 1
            }
        done
    done
fi
[[ ! -L data ]] || { echo 'data must not be a symlink.' >&2; exit 1; }
command -v docker >/dev/null || { echo 'Install Docker; generation also needs NVIDIA Container Toolkit.' >&2; exit 1; }
PROJECT="dmtec-$(printf '%s' "$ROOT" | cksum | awk '{print $1}')"
BASE=(docker --context "${DMTEC_DOCKER_CONTEXT:-default}" compose -p "$PROJECT")
if [[ $MODE == reuse ]]; then
    export QDRANT_PORT=${QDRANT_PORT:-6335}
    "${BASE[@]}" -f compose.handoff.yaml up -d qdrant
    exec .venv/bin/python scripts/transfer_harness_snapshot.py restore --repo "$ROOT" \
        --archive "$ARCHIVE" --qdrant-url "http://localhost:$QDRANT_PORT"
fi
export AI_SCIENTIST_GPU_IMAGE=${AI_SCIENTIST_GPU_IMAGE:-$PROJECT:gpu}
GPU=("${BASE[@]}" -f compose.yaml -f compose.rag.yaml -f compose.gpu.yaml)
if [[ $MODE == all ]]; then
    if ! "$SKIP_BUILD"; then "${GPU[@]}" build ai-scientist; fi
    "${GPU[@]}" up -d qdrant
    exec "${GPU[@]}" run --rm -T --env PYTHONPATH=/workspace/ai-scientist-d-mtec/src ai-scientist python -m scripts.run_full_cycle "$@"
fi
if [[ $MODE == generate ]]; then
    if ! "$SKIP_BUILD"; then "${GPU[@]}" build ai-scientist; fi
    "${GPU[@]}" up -d qdrant
    exec "${GPU[@]}" run --rm -T ai-scientist python -m scripts.prepare_rag_library "$@"
fi
exec "${GPU[@]}" run --rm -T ai-scientist python scripts/run_harness_matrix.py "$@"
