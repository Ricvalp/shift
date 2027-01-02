#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WANDB_SILENT=true
export MUJOCO_GL=disable JAX_PLATFORMS=cpu
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/shift/panda-jax"
mkdir -p -m 700 "$JAX_COMPILATION_CACHE_DIR"
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:?}" --cpu-bind=cores \
  .venv-panda-mjx/bin/python -B -u -m experiments.peano worker "$@" "${SLURM_ARRAY_TASK_ID:?}"
