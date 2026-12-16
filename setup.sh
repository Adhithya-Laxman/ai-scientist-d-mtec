#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
CHECK=false
case "${1:-}" in
    --help)
        echo 'Usage: ./setup.sh [--check]'
        echo 'Install locked Python dependencies and the sibling scoring toolkit.'
        echo '--check validates existing software without downloads or model calls.'
        exit 0 ;;
    --check) CHECK=true; shift ;;
esac
[[ $# == 0 ]] || { echo 'Unknown setup option; use --help.' >&2; exit 2; }
[[ ! -L data ]] || { echo 'data is a symlink; copy organized into a real local data directory.' >&2; exit 1; }
command -v chromium >/dev/null || command -v chromium-browser >/dev/null || command -v google-chrome >/dev/null || {
    echo 'Install Chrome/Chromium first (Ubuntu: sudo apt-get install chromium-browser), or use docs/WINDOWS_DOCKER.md.' >&2; exit 1;
}
command -v libreoffice >/dev/null || command -v soffice >/dev/null || {
    echo 'Install LibreOffice first (Ubuntu: sudo apt-get install libreoffice-writer libreoffice-impress).' >&2; exit 1;
}
if [[ ! -d ../command_line_scoring ]]; then
    if "$CHECK"; then
        echo 'Missing ../command_line_scoring; run ./setup.sh with repository access.' >&2; exit 1
    fi
    git clone --branch openai-compatible-endpoints https://gitlab.ethz.ch/adevos/command_line_scoring.git ../command_line_scoring
    git -C ../command_line_scoring checkout be82e05
fi
if ! "$CHECK"; then
    command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/getting-started/installation/' >&2; exit 1; }
    UV_PROJECT_ENVIRONMENT="$ROOT/.venv" uv sync --locked --extra test --extra toolkit --extra harness --extra dashboard
fi
[[ -x .venv/bin/python ]] || { echo 'Missing .venv; run ./setup.sh.' >&2; exit 1; }
.venv/bin/python -m ai_scientist --help >/dev/null
echo 'Software setup checked. Existing toolkit checkout and credentials were preserved.'
[[ -d data/organized ]] || echo 'Next: copy your organized folder to data/organized (no symlink).'
[[ -f .env ]] || echo 'Before model calls: create a private .env with your own SWISSAI_RESEARCH_API_KEY.'
