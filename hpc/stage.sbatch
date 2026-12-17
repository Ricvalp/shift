#!/usr/bin/env bash
# Resources, GPU model, log patterns and concurrency come from the frozen row launcher.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
manifest=$1
stage=$2
index=$3
if [[ "$index" == array ]]; then
    index=${SLURM_ARRAY_TASK_ID:?}
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
flags=()
case "${7:?}" in
    new) ;;
    resume) flags+=(--resume) ;;
    *) exit 2 ;;
esac
flags+=(--wandb "${8:-disabled}")
srun .venv/bin/python -m rechunk run "$manifest" "$stage" --index "$index" --root "$4" --data "$5" --expected-manifest "${6:?}" "${flags[@]}"
