# Experiment 1B · How often should the pushing policy replan?

The policy predicts 16 velocity commands. The corrective teacher changes eight, then appends the remaining expert suffix. Each command lasts 50 ms. This study asks whether executing all eight corrective commands before replanning changes the relative performance of PATCH and bounded shooting. A policy trained on corrective labels still predicts its own commands at deployment.

| Stage | Prefix length before correction | Correction length B | Commands per policy call | Policy training |
|---|---:|---:|---:|---|
| 1 · Archived baseline | 4 | 8 | 4 | Frozen |
| 1 · Full correction interval | 4 | 8 | 8 | Frozen |
| 1 · Frequent replanning | 4 | 8 | 2 | Frozen |
| 2 · Full pipeline | 8 | 8 | 8 | New fits |

Both stages use the [compliant planar pushing task](pushing_model.md) and the [original five-seed protocol](recovery.md#1b-shooting-comparison). Seeds 3321–3325 share one demonstration, goal, world-model training set and controlled evaluation grid. Report variation across the five fits. The many rollouts from each fit share weights.

## Stage 1 · Deployment only

The launcher verifies the five original `runs/pushing-shooting-<seed>` directories and reads their saved handoffs, ordered batches, goals, EMA checkpoints and reference trajectories. It re-scores the original four-command runs and checks the results against every selected trial. Then it evaluates eight commands per call, publishes that report and continues to two. No policies or world models are fit in this stage. All rollouts use the same physical simulator.

From the repository root in the original environment, preview the full plan with `--plan`. Remove that flag to run. The two stages have separate commands and output directories. Each worker handles one seed with one CPU compute thread. An interval finishes across all requested seeds before the next starts.

```bash
source .venv/bin/activate
export WANDB_PROJECT=shift

python -m experiments.pushing_horizons stage1 \
  --source runs --out runs/pushing-horizons \
  --workers 5 --resume --wandb online --plan
```

Append `--through 8` to stop after the eight-command report. Resume without that option to include two commands. To recover after interruption, repeat the same launch with `--resume`. Verified trajectory batches remain reusable, including batches shared by byte-identical checkpoints within a seed. Use a fresh directory if the source, seed set or study code changes. The default uses all five seeds. The optional `--seeds 3321` selects one. Use `--wandb disabled` for local output only.

### Fair comparison

The handoff after the original four commands stays fixed. The same number of physical steps remain in each paired trial. At the end, execute a partial chunk if needed. The random stream is keyed by fit and phase and shared by policy call index. After the first call, different intervals use the same draw index at different physical times. The evaluator checks the common first two or four controls and resulting states against the original traces exactly. For example, an eight-command policy must match its original four-command trajectory through step four. Differences at step eight can reflect the extra replan at step four.

The eight rows are continued BC, PATCH, shooting, direct, matched PATCH and shooting, and PATCH and direct on their own shared starts. The internal names `ReCHUNK` and `Paired lift` denote PATCH with all its labels and PATCH matched to direct, respectively. Matching concerns training inputs. Every policy sees the same held-out evaluation handoffs.

- Compare each frozen policy at eight versus four commands to isolate the effect of delaying replanning. Use two versus four for the opposite intervention.
- Compare PATCH minus shooting at a fixed interval, then compare that gap across intervals within each fit. Report all-label and matched comparisons separately. Equal improvement of both methods does not imply a growing advantage for PATCH.
- Success requires simultaneous object translation error at most 2 cm and wrapped angle error at most 0.15 rad. Any-frame success includes the initial handoff frame, as in the original study. Final success uses only the last pose.
- Tracking measures scaled full-state distance, T translation in metres and wrapped angle in radians from the time-aligned expert at steps four and eight and averaged over all post-handoff steps. An earlier return to the demonstration can coexist with similar final task scores.
- Each fit has 1,176 controlled trials, 24 natural handoffs and eight resets per policy and dynamics condition. Keep these splits separate. Differences in the CSVs are left minus right in the original units. Positive success differences and negative error differences favor the left policy. Markdown reports give success differences in percentage points with sample standard deviations across seeds.

### Reading an active run

```bash
cat runs/pushing-horizons/progress.json
cat runs/pushing-horizons/k4/report/report.md
cat runs/pushing-horizons/k8/report/report.md
cat runs/pushing-horizons/k2/report/report.md
```

Each report appears once the corresponding five receipts and paired results verify. Under each interval, `report/summary.csv` and `report/paired.csv` give seed means, standard deviations and paired outcome counts. Each `seed-<id>/` contains `trials.csv`, `policies.csv`, `comparisons.csv`, the shared initial states in `handoffs.json`, and the checkpoint-to-trace lookup in `trace-map.json`. The latter maps each dynamics condition and policy name to `rollouts/<checkpoint hash>/eval-<group>.npz`. Each archive holds the states, actions and goal, in the handoff order.

Generate a single comparison from the verified receipts. With `--through 8` the report uses K=4 and K=8 and writes `comparison-k8.md`. After K=2 finishes, omit that option to include all three in `comparison.md`. Each report also gives the change in the PATCH minus shooting gap, calculated within each seed before averaging. A positive change in the gap can still leave PATCH trailing shooting.

```bash
python -m experiments.pushing_horizons.compare runs/pushing-horizons --through 8
python -m experiments.pushing_horizons.compare runs/pushing-horizons
```

Open a seed's `motion.html` to watch the contact-phase trial with zero horizontal offset, largest positive vertical offset and draw zero. The same example is used for every method, independent of success. W&B groups start with `pushing-frozen-`. Each run is one fit and interval. The recorded training config retains `cfg.K=4`, while `eval_k` identifies the actual execution interval. Look under `exact/controlled`, `standard/controlled`, `multistep/controlled`, `paired/` and `motion/`.

## Stage 2 · Regenerate the data and train at K=B=8

This separate command starts the full pipeline. Add `--plan` for a read-only preview.

```bash
source .venv/bin/activate
export WANDB_PROJECT=shift

python -m experiments.pushing_horizons stage2 \
  --source runs --out runs/pushing-k8-full \
  --workers 5 --resume --wandb online
```

The existing full shooting runner trains the same one-demonstration base and the two learned dynamics models using the original seeds and settings. It regenerates prefixes, handoffs, corrections and post-training datasets for all 12 policy rows. The only configuration override is `{"K": 8}`. Within each fit the controller and perturbations extend the original prefixes by four commands. The code checks that the original first four commands, data and independent fits agree. Validation horizons that coincide at K=B are counted once.

The new handoffs are four steps later and may be harder. **Compare methods within Stage 2.** A difference from Stage 1 could reflect starting states, the remaining task duration, the training distribution, or the execution interval. Each fit writes the standard recovery artifacts to `seed-<id>/`. The verified combined report is `runs/pushing-k8-full/report/report.md`. The paired tables report missing fits for any empty-label fallback. W&B uses the native training groups with the new eight-step configuration.

## Software checks

```bash
python -m pytest -q tests/test_pushing_horizons_*.py \
  tests/test_pushing_comparison.py tests/test_pushing_reuse.py tests/test_pushing_seeds.py
```

The tests use invented trajectories, identities, cohorts and subprocesses. No simulator rollouts, model training or tracking sessions are started by these checks.
