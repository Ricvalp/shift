#!/usr/bin/env bash
# Run at the destination of a results-only copy. Requires rsync on both sides.
set -euo pipefail
src=${1:?Usage: hpc/results.sh HOST:/absolute/path}
src=${src%/}
mkdir -p plans runs/push
rsync -a -s --include='*.json' --exclude='*' "$src/plans/" plans/
rsync -a -s --exclude='models/' --exclude='journal/' --exclude='.*' \
   --include='*/' --include='*.json' --exclude='*' "$src/runs/push/" runs/push/
