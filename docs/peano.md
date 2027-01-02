# Peano · Parallel PATCH experiments

[Pendulum protocol](peano_pendulum.md) · [Planar pushing protocol](peano_pushing.md) · [Research plan](experiment_plan.md) · [Partition and CUDA checks](../hpc/hpc_quickstart.md)

[Pushing horizons and new motions](peano_paths.md) · [Held-out pushing confirmation](peano_confirmation.md) · [PandaPickCube with differentiable physics](panda_study.md)

Start the pendulum and differentiable planar pushing pilots together. They build their inputs from the checkout, so no workstation data or old checkpoints need to be copied. These studies use the pendulum and the smooth planar pusher. The public Push-T workflow remains in [RUN_PHASE1.md](../RUN_PHASE1.md).

## 1. Connect and prepare

Use `ssh peano` from the laptop. From the workstation, leave the laptop's `peano-session` open and use the existing control socket.

```bash
ssh -a -o ProxyCommand=false -S "$HOME/.ssh/peano-session" peano
```

On Peano, run the following at each login.

```bash
cd "$HOME/shift"
module load slurm/slurm/25.05
source .venv/bin/activate
export WANDB_PROJECT=shift
squeue -u "$USER"
```

For a **fresh clone**, before activation, run `bash hpc/peano/setup.sh` from the root. It uses uv, Python 3.11.11, Torch 2.7.1 with CUDA 12.8, the core requirements, Pillow and the W&B SDK. It checks an existing environment without overwriting it. To complete an interrupted installation in a dedicated environment, use `bash hpc/peano/setup.sh --install`. For machines with no wheel downloads, see the [offline preparation instructions](../RUN_PHASE1.md). Run the optional [GPU check](../hpc/hpc_quickstart.md) after changing the environment or accelerator.

Use `wandb login` on Peano if needed. Set `WANDB_ENTITY` if you want to direct logs to a specific team. Leave `WANDB_RUN_ID`, `WANDB_SWEEP_ID` and `WANDB_RESUME` unset. Each process owns its own run. Replace `--wandb online` with `--wandb offline` to queue SDK logs locally, or omit it for local files alone. Local checkpoints and CSVs remain authoritative even if tracking fails.

**Keep the checkout and environment unchanged while any jobs are queued, running or awaiting retry.** The launcher fingerprints source, configuration and package versions. A worker stops if its code or runtime has changed. Between completed runs use `git pull --ff-only --no-recurse-submodules origin master` in a clean checkout.

## 2. Check the pipeline

On the workstation, these user-run numerical tests check contact derivatives and the full correction with no suffix.

```bash
source .venv/bin/activate
python -m pytest -q scientific_checks/test_pushing_geometry.py
```

On the **Peano login node**, preview both pilots without writing files or submitting anything.

```bash
python -m experiments.peano plan pendulum --profile pilot --wandb online
python -m experiments.peano plan pushing --profile pilot --wandb online
```

Submit the two pilots. Each command returns after queuing the dependent arrays. They run independently, so no tmux session or persistent SSH connection is needed after submission.

```bash
python -m experiments.peano submit pendulum --profile pilot \
  --out runs/peano/pendulum-pilot --wandb online

python -m experiments.peano submit pushing --profile pilot \
  --out runs/peano/pushing-pilot --wandb online
```

The pendulum pilot runs 42 tasks in eight array elements. Pushing runs 104 tasks in 13 elements. It includes both correction lengths and all four metrics. A pilot checks execution, logging and pairing. Use the full profiles for scientific comparisons.

## 3. Monitor, verify and resume

```bash
squeue -u "$USER" -o '%.18i %.34j %.8P %.10T %.10M %R'
python -m experiments.peano status runs/peano/pendulum-pilot
python -m experiments.peano status runs/peano/pushing-pilot
```

After the report jobs finish, verify all expected files. The check returns a nonzero exit code on incomplete or changed results. It streams the files once, so use the lighter status command for frequent checks.

```bash
for run in runs/peano/{pendulum,pushing}-pilot; do
  python -m experiments.peano status "$run" --verify && cat "$run/report/report.md"
done
```

- **Identify an issue** with the printed `sacct` command, then read the relevant `logs/*.err` and `logs/*.out`. A downstream job may be cancelled because an earlier array failed. Start with the failed task.
- **Resume** after the old jobs have left the queue. For example, run `python -m experiments.peano resume runs/peano/pushing-pilot`. The launcher verifies completed work, resubmits unfinished tasks and reconstructs their dependencies. If a method failed in a shared allocation, completed methods in that allocation remain valid. Partially completed training uses its saved checkpoint where available. Scientific inputs and resource settings are fixed by the plan. Use a fresh output directory for a changed study.
- **Inspect** `plan.json`, `submissions/*/jobs.json`, `.attempts/` and `.completed/` for the protocol, array IDs, attempts and checksums. The output directories contain the generated data, decision records, checkpoints, evaluation trajectories and reports. Keep the full run root together. Local W&B SDK files live separately under `runs/tracking/`. Status flags failed logging in the task's `tracking.json`.
- **Review** the paired IDs and acceptance counts, empty-label fallbacks, finite losses, scores and physical playback before increasing the scale. On W&B filter the `shift` project by group, beginning with `peano-pendulum-d`, `peano-pushing-` or `peano-k8-`. Look at the report run for paired summaries and the policy runs for learning curves. Motion appears in the pendulum report and individual pushing policies.

## 4. Run development in parallel

After the pilots, start the full pendulum development bank. In parallel check **one full pushing seed** against the historical standard eight-command study before scaling. The cluster regenerates base weights, prefixes and labels. CUDA and CPU training can differ, so investigate differences before interpreting new scores alongside old ones.

```bash
python -m experiments.peano submit pendulum --profile full --data-seed 3321 \
  --out runs/peano/pendulum-d3321 --wandb online

python -m experiments.peano submit pushing --profile full --seeds 3321 \
  --out runs/peano/pushing-check-3321 --wandb online
```

After checking the first seed, run the complete five-seed development comparison. It intentionally refits seed 3321 so that every paired result belongs to one verified plan. The check run never enters the aggregate twice.

```bash
python -m experiments.peano submit pushing --profile full \
  --out runs/peano/pushing-development --wandb online
```

| Full study | Principal comparison | CPU tasks | GPU tasks | Array elements |
|---|---|---:|---:|---:|
| Pendulum, one dataset | Constrained PATCH vs CCIL-MS, final upright hold | 454 | 0 | 33 |
| Planar pushing development | PATCH vs CCIL-MS, final pose success at K=4 | 401 | 115 | 56 |
| Optional K=8 replication | Eight-action execution and correction, three dynamics | 241 | 175 | 60 |

The CPU count includes the report. The pushing GPU count includes the frozen base evaluations. The optional K=8 study trains fresh models. Skip it if the earlier comparison suffices.

```bash
python -m experiments.peano submit k8 --profile full \
  --out runs/peano/pushing-k8 --wandb online
```

## Intermediate supervision

The [intermediate supervision comparison](peano_pushing.md#intermediate-supervision) keeps exact dynamics, standard geometry, H=B=16 and K=4. It generates both arms together in a fresh directory. Leave the existing development directory intact. The pilot has eight Slurm array elements, the five-seed run has 33. At most four elements from an array run at once with these commands.

On the workstation, the focused user-run physics check is `.venv/bin/python -m pytest -q scientific_checks/test_pushing_geometry.py -k intermediate`.

On Peano, update the checkout after prior jobs have finished and submit the pilot.

```bash
cd "$HOME/shift"
git pull --ff-only --no-recurse-submodules origin master
module load slurm/slurm/25.05
source .venv/bin/activate
export WANDB_PROJECT=shift

python -m experiments.peano submit pushing --intermediate \
  --profile pilot --max-parallel 4 --wandb online \
  --out runs/peano/pushing-intermediate-pilot
```

After completion, check the pilot. Review the 20 controlled policy rows, the repeat and intermediate contrasts, training pool sizes, fallback flags and replay. The pilot uses 81 controlled trials and checks execution only.

```bash
pilot=runs/peano/pushing-intermediate-pilot
python -m experiments.peano status "$pilot" --verify && cat "$pilot/report/report.md"
```

Submit the five paired fits with the same settings. The scheduler handles the dependencies and logs to the W&B project `shift`.

```bash
python -m experiments.peano submit pushing --intermediate \
  --profile full --max-parallel 4 --wandb online \
  --out runs/peano/pushing-intermediate
```

After completion, verify the run and review the paired policy results.

```bash
run=runs/peano/pushing-intermediate
python -m experiments.peano status "$run" --verify && cat "$run/report/report.md"
```

Use the [resume procedure](#3-monitor-verify-and-resume) for interruptions. A completed run can still be checked with `status --verify` after a source update. To resume an older run, first restore its original checkout and package versions.

## Constrained pushing

The [next 1B study](peano_pushing.md#constrained-pushing) compares ordinary PATCH, constrained PATCH and CCIL-MS at three training disturbance radii. It reuses the initial-state supervision from development. The pilot takes 13 Slurm array elements, the five paired fits take 55. Each student element trains or evaluates up to four policies on one H200. These commands cap simultaneous elements at four per array. Each stage waits for the previous one.

Run the new numerical checks on the workstation. These include two active velocity bounds with a known solution, an infeasible endpoint, contact derivatives and solver costs.

```bash
.venv/bin/python -m pytest -q scientific_checks/test_pushing_constrained.py
```

On Peano, update the checkout after prior jobs finish. Use a fresh directory for each study.

```bash
cd "$HOME/shift"
git pull --ff-only --no-recurse-submodules origin master
module load slurm/slurm/25.05
source .venv/bin/activate
export WANDB_PROJECT=shift

python -m experiments.peano submit pushing --constrained \
  --profile pilot --max-parallel 4 --wandb online \
  --out runs/peano/pushing-constrained-pilot
```

When the pilot finishes, verify the artifacts and read the report.

```bash
pilot=runs/peano/pushing-constrained-pilot
python -m experiments.peano status "$pilot" --verify && cat "$pilot/report/report.md"
cat "$pilot/report/pulses.csv"
cat "$pilot/report/rejections.csv"
```

Expect 32 controlled policy rows in `summary.csv` with 81 trials per fit, three paired contact clips and 24 proposals per teacher and radius. Review clipping, ordinary bound failures, retries, rejection reasons and BC fallbacks. If the pilot never encounters a bound, the numerical tests provide a separate check of that branch. Keep all three radii in the full study regardless of their ordering in the pilot.

After review, submit the full study on Peano.

```bash
python -m experiments.peano submit pushing --constrained \
  --profile full --max-parallel 4 --wandb online \
  --out runs/peano/pushing-constrained
```

When the full study finishes, verify all five fits.

```bash
run=runs/peano/pushing-constrained
python -m experiments.peano status "$run" --verify && cat "$run/report/report.md"
```

Use the [resume procedure](#3-monitor-verify-and-resume) for interruptions. Preserve the same checkout and environment until the run completes.

## Constrained pushing step budget

Use the completed full constrained run as a read-only source. This diagnostic asks how many more training labels constrained PATCH can generate at a higher integration budget, and how much extra solver work it takes. It runs on CPUs and stops before policy training.

On the Peano login node, run this once.

```bash
(
  set -e
  cd ~/shift
  git pull --ff-only --no-recurse-submodules origin master
  module load slurm/slurm/25.05
  source .venv/bin/activate
  export WANDB_PROJECT=shift

  python -m experiments.peano submit pushing \
    --profile full \
    --retry-from runs/peano/pushing-constrained \
    --out runs/peano/pushing-constrained-retry \
    --cpu-workers 12 --max-parallel 4 \
    --wandb online
)
```

For a read-only preview, replace `submit` with `plan` and omit the `--out` line. The first job verifies the original files and freezes the selected inputs. Each selected correction restarts with a limit of 512 accepted bounded steps. Only cases that exhaust this budget restart at 2,048. A skipped case still gets a receipt in the second array. The original 47 step-limit failures give 96 tasks in 10 Slurm array elements, with up to 48 concurrent solves. If interrupted, [resume](#3-monitor-verify-and-resume) the new retry directory.

After completion, verify the run and review the report.

```bash
cd ~/shift
run=runs/peano/pushing-constrained-retry
.venv/bin/python -m experiments.peano status "$run" --verify && cat "$run/report/report.md"
```

Check `report/summary.csv` for newly accepted labels, coverage over the full bank and solver costs at each radius. Inspect `report/seeds.csv` and `report/attempts.csv` for individual fits and proposals. In the W&B group beginning with `peano-pushing-retry-`, see `budget/` for the same comparisons and `motion/` for one predetermined example per radius. Local replays are in `report/motion.html`. Review the gain before deciding whether to retrain any affected policies.

## Constrained pushing policy refits

The [budget study](#constrained-pushing-step-budget) recovered every missing label at 512 bounded integration steps. This experiment tests whether training on those labels improves **autonomous final success**. Use the same Peano checkout, environment and GPU partition as the original constrained study. Both completed source directories must remain in place. The command reads the original run path from the retry manifest.

On the Peano login node, submit once.

```bash
(
  set -e
  cd ~/shift
  git pull --ff-only --no-recurse-submodules origin master
  module load slurm/slurm/25.05
  source .venv/bin/activate
  export WANDB_PROJECT=shift

  python -m experiments.peano submit pushing \
    --profile full \
    --refit-from runs/peano/pushing-constrained-retry \
    --out runs/peano/pushing-constrained-refit \
    --gpu-workers 4 --max-parallel 3 \
    --wandb online
)
```

For a read-only preview replace `submit` with `plan` and omit the `--out` line. The expected stages are CPU preparation, 11 student tasks packed onto three H200s (4 + 4 + 3), then one CPU report. The launcher checks both source runs before fitting. The four unchanged policies and all controls keep their original scores and checkpoints. Only the new run writes output. For interruptions, [resume](#3-monitor-verify-and-resume) the refit directory.

After the last job finishes, verify the run on Peano.

```bash
cd ~/shift
run=runs/peano/pushing-constrained-refit
.venv/bin/python -m experiments.peano status "$run" --verify && cat "$run/report/report.md"
```

Read the [paired comparison protocol](peano_pushing.md#policy-refits-at-512-steps). In the W&B group beginning with `peano-pushing-refit-`, open the report run for `summary/`, `deltas/` and `motion/`. Each new student also logs `post/`, `policy/` and `motion/contact`. The report directory contains the same comparisons and `motion.html`. Use `provenance.csv` to distinguish reused policies from new ones.

## 5. Confirm separately

Freeze the analysis before looking at new confirmation outcomes. For pendulum, submit the [five independent banks](peano_pendulum.md) and use the documented `pendulum_combine` command. The primary evidence is the paired difference across banks. The development bank stays out.

For pushing, record one metric and one correction length using development data. The following **preview** uses rotation with 16 PATCH actions and eight CCIL-MS actions as an example. Substitute the frozen choice and change `plan` to `submit` with a fresh `--out` when ready. Do not select by confirmation outcome.

```bash
python -m experiments.peano plan pushing --profile full --confirm \
  --geometries rotation --horizons 16 --shooting-horizon 8 --wandb online
```

Confirmation uses five fresh fit seeds, 49 fresh offsets per phase, a separate zero control and three dynamics conditions. The [pushing guide](peano_pushing.md) describes the matched comparisons and independent baseline tuning. Additional interventions in the [research plan](experiment_plan.md), including 128-step pendulum recovery and longer pushing predictions, remain later studies. Confirmation of a constrained solver or new disturbance radius would need its own locked protocol.

## Resource controls

| Option | Default | Meaning |
|---|---|---|
| `--partition gpuq` | H200 | Use `--partition aiq` for one B200 per GPU element. Pick one family for a comparison. |
| `--cpu-partition gpuq` | CPU cores on gpuq | No GPU requested. The CPU worker hides any unassigned devices. |
| `--cpu-workers 16` | 16 | Independent single-threaded CPU processes in each CPU element, maximum 32 |
| `--gpu-workers 4` | 4 | Independent processes sharing one GPU in each GPU element, maximum 8 |
| `--max-parallel 16` | 16 | Concurrency cap per array, independent across submissions |
| `--shards 4` | 4 | Pushing proposal splits per teacher. Natural and assisted pairs stay together. |

Default full CPU bundles request 16 cores and 64 GiB for up to six hours. Full GPU bundles request eight cores, 48 GiB and one GPU for up to four hours. Small stages request fewer cores. The pilot measures actual training throughput and memory needs. Four clients passed a synthetic concurrency check on an H200. Training throughput still needs measurement. Use the same options on `plan` and `submit`. To reduce pressure on the tracker or shared storage, lower `--max-parallel`. Multiple studies each get their own cap.

The launcher splits arrays at Peano's observed 1,001-element limit and uses `afterok` barriers. Each bundle spawns independent processes. A process owns its random streams and files. Methods can execute concurrently, with one shared base and evaluation bank per fit and no shared optimizer. BLAS and Torch CPU thread counts are one. CUDA uses deterministic algorithms with TF32 disabled. Concurrent solver timings reflect shared-node load, so use dedicated allocations for timing claims.
