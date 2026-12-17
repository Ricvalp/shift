# Tracking Push-T with Weights & Biases

## Enable tracking

Training always writes local histories and checkpoints. W&B is optional. On each machine where you want tracking, activate the project environment and install the [pinned SDK](https://pypi.org/project/wandb/0.31.3/). On Peano, do this before freezing the GPU manifest. The doctor checks the installed version without starting the SDK.

```bash
python -m pip install -r requirements-wandb.txt
python -m pip check
python -m rechunk doctor --push --wandb
export WANDB_PROJECT=rechunk
export RECHUNK_WANDB=offline
```

Set `WANDB_ENTITY` if you want to use a specific team. Repeat the exports after each login. The standard [operator guide](../RUN_PHASE1.md) commands now track the training jobs and workstation reports. The Slurm launcher passes the mode to each training task. Project and entity follow the environment inherited by the job. Keep the same settings on the workstation for reports.

| Mode | Behavior |
|---|---|
| `disabled` (default) | Local scientific files only. The SDK is never imported. |
| `offline` | Adds W&B records under `runs/tracking/wandb/` for later synchronization. |
| `online` | Sends metrics during training. Use only where the compute nodes have approved outbound connectivity. |

For a live dashboard, authenticate interactively on the machine that will upload and select online mode.

```bash
wandb login
export RECHUNK_WANDB=online
```

Keep keys out of project files, CLI arguments and Slurm scripts. No key is required for offline mode. A per-command `--wandb offline`, `--wandb online` or `--wandb disabled` overrides `RECHUNK_WANDB` on `submit`, `run`, `aggregate` and `log-saved`. Setting `WANDB_MODE` alone never enables this integration. Clear conflicting `WANDB_MODE` and any global `WANDB_RUN_ID`, `WANDB_RESUME` or `WANDB_SWEEP_ID` before using online tracking. Planning, freezing, checking status and data commands never start W&B.

## What appears in the dashboard

The group combines the profile and a manifest hash prefix. Each world model, base policy and post-training task has one run per attempt. Filter by job type, seed, reference ID and `saved_replay`. The configuration includes the complete manifest digest, scientific settings, training and evaluation environments, data and code fingerprints, and identifies our local Push-T implementation. Checkpoints, datasets, demonstrations and rollout traces stay local. The integration disables automatic source, Git, requirements and console capture. The SDK can still record system performance. Keep the project private.

- **Training curves** appear at update 1, every 10 updates in the pilot or 100 in the full profile, at each checkpoint and at the final update. The cadence follows `max(1, checkpoint // 5)`. The horizontal axis is the model's own optimizer update. `loss` is the latest minibatch objective before the update. `interval_loss` averages all minibatch objectives since the previous point. `grad_l2` is the pre-optimizer norm over all parameter gradients. Also inspect learning rate, cumulative draws, distinct indices seen and live updates per second. Rate measurements include validation and checkpoint writes when applicable.
- **World model** loss is the mean squared error over five standardized next-observation channels. Checkpoint validation, best validation and its update follow the fixed selection rule. Calibration tables include error distributions, thresholds and exceedance counts by horizon and contact stratum. Empty strata have zero windows and missing failure counts.
- **Base and post policies** use mean per-example flow-matching squared error summed over the entire 16 × 2 target. Augmented policies separate original and added examples in the current minibatch. All policies keep the fixed final update and EMA. Test performance never selects a policy checkpoint.
- **Post-training** uses one curve per unique supervision set. The `post/arms` table maps all named arms to curve names and checkpoint hashes, including duplicate supervision, label and source counts, added exposure and zero-yield BC fallbacks. Consult the corresponding base run for the frozen parent. Count independent experimental units using the manifest.
- **Aggregate reports** cover proposal drift and collapse, teacher yield, rejection reasons, cost, physical benefit and matched contrasts. Evaluation adds recovery, peak coverage, success, recovery time, uncertainty, missingness and fallback indicators. The report uses the saved balanced estimates. Individual teacher and evaluation shards stay in the local ledger.

To include saved figures, add `--wandb-figures` to an aggregate command at its normal review gate. For example, after retrieving and verifying the pilot results, use this **in place of** the final pilot aggregation command.

```bash
python -m rechunk aggregate plans/pilot.json --out results/pilot --wandb offline --wandb-figures
```

The early reports attach the physical teacher check. The final report also attaches the recovery overview maps and disturbance-magnitude curves for both proposal conditions and each analysis, with their original captions. Figure logging reads existing PNGs and captions.

## Synchronize offline runs

The compact scientific transfer includes JSON training histories. W&B's own offline files live separately. If needed, copy them after the jobs finish from the SSH client, using the same Peano directory as in the staging guide. Use a separate destination to avoid mixing cluster and local records.

```bash
mkdir -p runs/peano-tracking
rsync -a -s "peano:${RECHUNK_ROOT:?set the Peano directory}/runs/tracking/wandb/" runs/peano-tracking/
```

On an authorized networked machine with the SDK installed, first list the runs. Choose a completed attempt for each scientific task. The [pinned sync CLI](https://github.com/wandb/wandb/blob/v0.31.3/wandb/cli/cli.py) accepts a run directory. The last line uploads that run.

```bash
find runs/peano-tracking -maxdepth 1 -type d -name 'offline-run-*'
read -r -p 'Offline run directory to upload? ' run_dir
wandb login
wandb sync --dry-run "${run_dir:?select a completed offline run}"
wandb sync "${run_dir:?select a completed offline run}"
```

For workstation reports, use `runs/tracking/wandb/` as the search directory.

## Resume and recover missing charts

Continue interrupted work with the usual `--resume`. Each retry gets a fresh W&B ID in the same manifest group. It replays checkpointed curves and completed model histories before logging new updates. The local optimizer, EMA, sampler and RNG checkpoint determines the restart. Earlier partial attempts remain visible. Filter to the completed attempt for analysis. Timing is live only.

An explicit tracking request checks the SDK pin before starting work. A runtime SDK error prints a warning and leaves local training and reports intact. Completed scientific tasks are skipped by the runner. To recreate missing charts from a completed directory, use `log-saved` on the workstation. These examples use existing pilot outputs. Replace `wm` with `base` or `post` for the other training stages. The command checks the manifest and compact receipts, reads saved summaries and creates a fresh W&B run. It never loads weights, trains, evaluates or renders figures.

```bash
wm=$(python -c 'import json; print(json.load(open("plans/pilot.json"))["rows"]["wm"][0]["id"])')
python -m rechunk log-saved plans/pilot.json "runs/push/$wm" --wandb offline
python -m rechunk log-saved plans/pilot.json results/pilot --wandb offline --wandb-figures
```

Use either a saved replay or an offline sync for a given history to avoid duplicate dashboard entries. Keep the local receipts, checkpoint lineage and original reports in the final archive regardless of W&B availability.
