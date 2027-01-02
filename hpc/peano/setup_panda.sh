#!/usr/bin/env bash
# Explicitly run this from ~/shift on the login node. Leave the other studies' .venv alone.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
test -f experiments/panda/requirements-mjx.txt
env=.venv-panda-mjx
if [[ ! -e "$env" ]]; then
    uv venv --python 3.11.11 "$env"
fi
uv pip install --python "$env/bin/python" --torch-backend cu128 \
  -r experiments/panda/requirements-mjx.txt 'torch==2.7.1+cu128'
uv pip check --python "$env/bin/python"
"$env/bin/python" -B -m experiments.panda.study plan --profile pilot
