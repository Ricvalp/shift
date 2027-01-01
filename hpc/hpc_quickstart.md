# Running jobs on Peano

From your laptop, connect with `ssh peano`. On the login node, run

```bash
module load slurm/slurm/25.05
cd /hpc/home/phi/rvalperga/chronotree
mkdir -p hpc/logs
sinfo -o '%P %D %l %G'
```

## Choose a partition

| Partition | Hardware per node | Request one GPU |
|---|---|---|
| `aiq` | 7–8 NVIDIA B200s | `--gres=gpu:b200:1` |
| `gpuq` | 4 NVIDIA H200s | `--gres=gpu:h200:1` |
| `defq` | Default partition, 0 nodes at last check | Choose a GPU partition explicitly |

Peano reported a 100-hour limit on both GPU partitions on 16 December 2026.
Account limits may be lower. The last number in `--gres` is the GPU count.

## Submit a GPU check

Save this as `gpu_check.sbatch` in the repository root. Slurm opens the log
files before the script starts, so create `hpc/logs` first.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=gpu_check
#SBATCH --partition=aiq
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
srun .venv/bin/python -m stmem.doctor --device cuda:0
```

Submit from the repository root. To use an H200, add
`--partition=gpuq --gres=gpu:h200:1` before the filename.

```bash
job=$(sbatch --parsable gpu_check.sbatch)
job=${job%%;*}
echo "$job"
squeue -u "$USER"                         # PD = pending, R = running
tail -n 40 hpc/logs/gpu_check_${job}.{out,err}
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,NodeList
```

Use `scancel "$job"` to cancel the check. For training and evaluation, use the
[project launchers](single_reader_students.md) to handle checkpoints and logging.
