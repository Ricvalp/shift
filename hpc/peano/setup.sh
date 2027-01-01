#!/usr/bin/env bash
# Run explicitly from ~/shift on the login node. Leaves existing environments intact.
set -euo pipefail
test -f hpc/peano/setup.sh || { echo "Run from the shift repository root" >&2; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
mkdir -p hpc/logs
if [[ ! -e .venv ]]; then
    uv venv --python 3.11.11 .venv
elif [[ ! -x .venv/bin/python ]]; then
    echo ".venv exists but is not a Python environment" >&2
    exit 1
elif [[ ${1:-} != --install ]]; then
    echo "Keeping existing .venv. Use --install explicitly to install pinned packages into it."
    uv pip check --python .venv/bin/python
    .venv/bin/python -B -m rechunk.doctor --wandb
    exit
fi
uv pip install --python .venv/bin/python --torch-backend cu128 \
  -r requirements.txt -r requirements-wandb.txt 'torch==2.7.1+cu128' 'pillow==13.0.0'
uv pip check --python .venv/bin/python
.venv/bin/python -B -m rechunk.doctor --wandb
