#!/usr/bin/env bash
# The submitter sets the partition, named GRES (GPU stages only), array, logs and resources.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/shift-mpl-${USER}-${SLURM_JOB_ID}"
export WANDB_SILENT=true
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:?}" --cpu-bind=cores \
  .venv/bin/python -B -u -m experiments.peano worker "$@" "${SLURM_ARRAY_TASK_ID:?}"
