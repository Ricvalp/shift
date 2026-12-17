#!/usr/bin/env bash
# Run only from a local checkout, after the operator has created a dedicated destination.
set -euo pipefail
dest=${1:?Usage: hpc/stage_files.sh HOST:/absolute/path}
dest=${dest%/}
test -f rechunk/__main__.py
test -f data/pusht/SELECTED.json
# Positive source list also includes untracked implementation files.
rsync -a -s --exclude='__pycache__/' --exclude='*.pyc' --exclude='logs/' \
  --exclude='.*' rechunk configs tests scientific_checks docs hpc pyproject.toml \
  requirements.txt requirements-pusht.txt requirements-wandb.txt README.md RUN_PHASE1.md "$dest/"
rsync -a -s .python-version "$dest/"
rsync -a -s data/pusht/dataset data/pusht/audit data/pusht/selection.json \
  data/pusht/SELECTED.json "$dest/data/pusht/"
