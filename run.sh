#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR=/tmp HF_HOME="$PWD/.hf"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$TMPDIR/lvw-svg-pyc-$UID}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib:/usr/lib
export UV_CHECKPOINT="${UV_CHECKPOINT:-$PWD/../../unlimited-vector/checkpoint}"
py=.venv/bin/python
mlx=.mlx/bin/python
timed() {
  /usr/bin/time -l env DYLD_FALLBACK_LIBRARY_PATH="$DYLD_FALLBACK_LIBRARY_PATH" "$@"
}
shasum -a 256 -c frozen.sha256
case "${1:-}" in
  data)
    bash fetch.sh
    npm ci --ignore-scripts
    "$mlx" qwen.py teacher
    if [[ ! -s refined.json ]]; then "$mlx" refine.py; fi
    "$py" corpus.py
    "$py" selfcheck.py
    ;;
  baseline)
    timed "$mlx" qwen.py qwen-full
    timed "$mlx" base_text.py
    timed "$py" confirm.py
    timed "$py" eval.py qwen-full base-text baseline
    ;;
  train)
    "$py" selfcheck.py
    timed "$mlx" cache.py pairs validation heldout
    timed "$py" train.py
    ;;
  eval)
    timed "$py" eval.py candidate gate
    timed "$py" ablate.py
    ;;
  export)
    "$py" browser.py
    "$py" export.py
    "$mlx" stage.py | tee stage.log
    "$py" cards.py
    ;;
  publish)
    "$py" publish.py
    ;;
  *) echo 'Usage: bash run.sh data|baseline|train|eval|export|publish' >&2; exit 2 ;;
esac
