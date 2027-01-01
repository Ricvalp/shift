# Running SHIFT jobs on Peano

See the [submission guide](../docs/peano.md) for both pilots, the full studies, W&B, resource sizing and recovery. You can start from the laptop with `ssh peano`. From the workstation, with the laptop tunnel open, use

```bash
ssh -a -o ProxyCommand=false -S "$HOME/.ssh/peano-session" peano
```

On the login node use

```bash
cd "$HOME/shift"
module load slurm/slurm/25.05
sinfo -o '%P %D %l %G %c %m %t'
scontrol show config | grep MaxArraySize
# On a fresh checkout only
bash hpc/peano/setup.sh
source .venv/bin/activate
export WANDB_PROJECT=shift
python -m experiments.peano plan pushing --profile pilot --wandb online
```

## Choose a partition

| Partition | Hardware per node | Request one GPU |
|---|---|---|
| `aiq` | 7–8 NVIDIA B200s, 144 CPU cores | `--gres=gpu:b200:1` |
| `gpuq` | 3–4 NVIDIA H200s, 128 CPU cores | `--gres=gpu:h200:1` |
| `defq` | Default partition, 0 nodes at last check | Choose a GPU partition explicitly |

On 1 January 2027 both GPU partitions still reported a 100-hour limit, as in the 16 December quickstart. Check current availability and account limits. The last number in `--gres` is the GPU count. CPU stages request cores and memory without a GPU.

## Optional three-minute GPU check

The setup script creates `hpc/logs` before Slurm opens the log files. Submit from the repository root. The check runs four synthetic CUDA clients on the same GPU. To use a B200 add `--partition=aiq --gres=gpu:b200:1` before the filename.

```bash
job=$(sbatch --parsable hpc/peano/check.sbatch)
job=${job%%;*}
echo "$job"
squeue -u "$USER"                         # PD = pending, R = running
tail -n 40 hpc/logs/shift_check_${job}.{out,err}
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,NodeList
```

Success requires `COMPLETED`, exit `0:0` and `All four CUDA clients passed.` Use `scancel "$job"` to cancel only this check.
