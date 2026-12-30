# Pendulum policy learning on the workstation

**Start with 1C.0 and inspect it before running 1C or 1D.** The [boundary study](pendulum_boundary.md) evaluated a corrective action sequence followed by a frozen controller. Here the learned policy must control the pendulum on its own. No teacher, planner, future action or expert state is available to the policy during an evaluation branch.

| Study | Question | Policy at deployment |
|---|---|---|
| 1C.0, `diagnose` | Why did the original BC struggle to hold the pendulum upright? | One torque per state, demonstration-only training |
| 1C, `single` | Does training on individual corrective state-action pairs improve BC? | Predict and execute one torque |
| 1D, `chunk` | Can a policy learn whole corrective sequences and replan? | Predict 64 torques, execute the first four, then observe again |

All commands below are local CPU commands from the repository root in the existing recovery environment. Each worker uses a single Torch thread. Use a separate output directory per profile and keep 1C.0 separate from 1C and 1D. The default input is the completed `runs/boundary-full` study. Supply `--source PATH` on each study command if it lives elsewhere.

## Setup and checks

```bash
source .venv/bin/activate
export WANDB_PROJECT=shift
python -m pip check
df -h .
python -m experiments.pendulum_students diagnose report --profile full --plan
python -m experiments.pendulum_students single chunk report --profile pilot --plan
python -m experiments.pendulum_students single chunk report --profile full --plan
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_student*.py
```

Planning reads no checkpoints and starts no work or tracking. It lists tasks before reuse. Diagnostics count up to 400 archived disturbed starts before checking how many still have two seconds left. The software tests use invented fixtures.

The following **researcher-run scientific checks** execute small fits, physical replay, archived teacher alignment, media export and a temporary workflow. They leave the source study untouched and keep tracking disabled. If the boundary data live elsewhere, set `SHIFT_BOUNDARY` for these checks. Check `-rs` for skipped integration tests.

```bash
python -m pytest -q scientific_checks/test_student*.py -rs
```

## 1C.0 • Diagnose the baseline first

Use `wandb login` once if needed. All commands work with `--wandb disabled` (the default) or `--wandb offline` as well.

```bash
out=runs/pendulum-bc-check
python -m experiments.pendulum_students diagnose report \
  --profile full --out "$out" --workers 3 --resume --wandb online
python -m experiments.pendulum_students inspect --out "$out"
r="$out/$(cat "$out/LATEST")"
cat "$r/report.md"
xdg-open "$r/motion.html"
```

To see the archived policy alone first, append `--baseline-only` to the `diagnose report` command. This still runs closed-loop evaluation and generates the report. Repeat without that flag in the same directory to add the refits. It is also fine to go straight to the full diagnostic.

- **Historical** loads the verified BC from `bc/d3`. The boundary-hold column uses the original perturbed states with at least 100 steps left until step 500. Check it against the earlier 0/368. This is a new batched evaluation of the archived checkpoint. The denominator comes from the bank, and the score is never hard-coded. Use `source_start` in `eval/historical-k1/outcomes.csv` to trace individual cases. These training-derived cases stay separate from the independent reset scores.
- **Coverage and budget** use nested prefixes of 2, 4 and 8 of the same training demonstrations and two fixed validation episodes. Each combination of demonstration count and fit seed runs for 3,200 optimizer updates. Checkpoints at 200, 800 and 3,200 updates come from the same training trajectory. Seeds 3321–3323 give nine fits and 27 checkpoint evaluations plus the archived BC. The eight-demo, 800-update fit with seed 3321 targets the original recipe. Treat any discrepancy with the archive as a reproducibility question first. The pilot profile uses seed 3321 and 24 fresh resets. Full uses 64 fresh resets. Both use a diagnostic stream separate from the policy pilot and final test.
- **Task-space playback** in `motion.html` compares the actual pendulum under expert feedback, archived BC and the first available seed for the largest training subset at each budget. Inspect the clean reset, a perturbation and a balance probe. GIFs and contact sheets are under `motion/`. The gallery allows stepping through each motion. `displays.csv` records which cases and fits appear. Selections use fixed IDs, independent of recovery scores.
- **Action errors** in `diagnostics.csv` and `errors.csv` measure torque RMSE after clipping and preserve raw errors. Compare the same policy on clean expert states (`clean_expert`) and its own visited states (`clean`). For visited states we query the expert offline after the rollout. A gap alongside more states outside coverage suggests compounding errors. Compare training, unused demonstrations, validation and the fresh expert paths for signs of limited coverage. Errors aggregate individual decisions. Occupancy averages complete branches.
- **Near upright** covers ±8°. The expert switches to local feedback within 0.1 radian. The narrower balance region also requires angular speed at most 0.5 rad/s. Inspect local errors, the commanded torque at upright and the hold rate over a separate 5 × 5 grid of offsets up to ±0.08 rad and ±0.4 rad/s. Each diagnostic evaluation saves `linearization.csv` with left and right slopes at three step sizes and eigenvalues of the linearized closed loop. Only interpret the spectral radius as a local stability diagnostic when `linearization_valid` is true. That requires matching slopes and upright torque within 1e-8 of zero. Poor local balance can coexist with accurate swing-up.
- **Coverage distance** uses the nearest pre-action training state with wrapped angular difference and angular velocity divided by √9.81. The common threshold τ is the earlier bank's 95th percentile validation-to-training distance, frozen using all eight demonstrations. Distance above τ is a proxy for sparse coverage. It cannot establish the cause of failure. Each count uses one nested subset, so fit variability omits uncertainty over demonstration selection.

Inspect the clean and disturbed scores together. If even the archived policy cannot hold from near-upright probes, check equilibrium bias and local feedback before attributing failures to perturbations. If the longer fit improves clean behavior, document any revision to the student budget **before** using the final test. The diagnostic never selects a checkpoint or changes student settings automatically.

## 1C and 1D • Pilot, then full comparison

After reviewing 1C.0, run both policies on the same pilot evaluation bank.

```bash
out=runs/pendulum-students-pilot
python -m experiments.pendulum_students single chunk report \
  --profile pilot --out "$out" --workers 4 --resume --wandb online
python -m experiments.pendulum_students inspect --out "$out"
r="$out/$(cat "$out/LATEST")"
cat "$r/report.md"
cat "$r/pools.csv"
xdg-open "$r/motion.html"
```

Check the number of paired starts, fallback flags and missing tasks. The pilot uses 12 fresh resets and a single fit seed. It retains the full per-fit budget. A single seed is a workflow and behavior check.

Freeze the comparisons before the final test. The standard full run uses 100 fresh resets and five fit seeds (3321–3325). It schedules 10 base fits, 130 post-training fits, 60,000 total updates and 154,000 student evaluation branches. Leave several GB free for trajectories, checkpoints and media. Both policy families can also run separately by replacing `single chunk report` with `single report` and then `chunk report`, keeping the same profile and output root.

```bash
out=runs/pendulum-students-full
python -m experiments.pendulum_students single chunk report \
  --profile full --out "$out" --workers 4 --resume --wandb online
python -m experiments.pendulum_students inspect --out "$out"
r="$out/$(cat "$out/LATEST")"
cat "$r/report.md"
cat "$r/pools.csv"
xdg-open "$r/motion.html"
```

Optional controls can be specified in advance with `--blocks 64 16 --prefixes 4 1` on the combined command. The first flag adds a shorter correction window. The second executes just the first action of **the same fitted chunk** as a replanning control. Existing fits are reused with `--resume`. To add only the latter to an existing full run, use the following command. Label follow-ups chosen after seeing test scores as exploratory.

```bash
python -m experiments.pendulum_students chunk report \
  --profile full --out runs/pendulum-students-full --prefixes 1 \
  --workers 4 --resume --wandb online
```

Use `--seeds 3321 3322`, `--arms lift constrained` or `--pools matched` for subsets of a full study. A report covers all verified requests in the directory. An unrequested arm does not appear as pending. Check the planned task list, fit counts and `inventory.csv` before claiming the full matrix.

### What changes during learning

All policies take only sine and cosine of angle and angular velocity. A two-layer ReLU MLP with 128 units per hidden layer predicts H torques. Training minimizes mean squared error on normalized commands, with a common torque scale across chunk positions. Normalizers come from clean training windows and stay frozen across post-training. Adam uses learning rate 0.001 and weight decay 1e-5. Training is float32. Evaluation uses the saved weights in float64, applies the ±3 torque cap, and logs raw and applied commands.

The demonstration-only base trains for 800 updates, shuffling all complete windows within episodes in batches of up to 512 including the final short batch. Each of the eight demonstrations has 500 states and 499 recorded commands. Every post-training arm starts from the same base weights for its H and seed, with a fresh Adam state and 400 updates of 512 rows sampled with replacement. All share the same first 256 clean examples per update. The other half implements the chosen comparison. Checkpoints use the last update, with no validation or test selection.

| Arm | Second half of each update |
|---|---|
| `continued` | Independent samples of ordinary demonstration windows. This controls for the additional updates. |
| `duplicate` | Repeat nominal expert windows corresponding to accepted constrained-lift starts. |
| `copied` | Use those constrained-lift input states with the original expert commands at the same time offsets. In 1C this includes intermediate states from the corrected trajectory. |
| `shooting` | Bounded multi-start Levenberg–Marquardt shooting from the boundary study. This is our implementation. |
| `direct` | Bounded direct endpoint projection. |
| `lift` | Original horizontal lifting with the physical feasibility audit. |
| `constrained` | Horizontal lifting with torque bounds inside the correction solver. |

The default correction length B is 64. A retained window contributes B pre-action state and torque pairs in 1C, or its disturbed start and one H = B target vector in 1D. No padding or crossing episode boundaries. Matched updates within an architecture do not equalize the number of scalar targets or distinct input states across architectures. Changing H also changes the clean window count. The K = 1 versus K = 4 comparison on the same chunk model isolates the effect of execution cadence.

The importer verifies the original BC, demonstration archive and 100 teacher shards at `d3c3s3` (collection cap, correction cap and numerical scale all 3). It checks both lengths 64 and 16 once, even if training only one. It verifies pre-action alignment by replay and checks the stored physical and refined endpoint audits. It retains only the first model-valid restart if that restart passed the audit. It never searches later restarts for better realized behavior. Neither the oracle nor the downstream utility outcome selects labels.

- **Natural** uses every accepted start available to each method. The duplicate and copied controls follow constrained-lift support. Differences can reflect both coverage and quality.
- **Matched** uses the same intersection of starts across all four generators at that B, even for a run selecting fewer arms. Sampling order is paired on that support. Intermediate states may differ by method. The subset may be easier than the full proposal population.
- An empty pool falls back to the same continued-BC training stream. Such rows stay visible as fallbacks. They provide no evidence about the quality of that method's labels.

## Scores and uncertainty

Each fresh episode starts uniformly in angle [−1, 1] radians and angular velocity [−0.5, 0.5] rad/s. We evaluate a clean 500-step run from reset. Separate branches start at steps 100 and 350 of an expert trajectory. At each time there is one zero-offset control and four disturbed starts at 0.5, 1, 2 and 4 times τ along the same direction in scaled state space. A direction is redrawn only if necessary to keep every starting speed inside the frozen envelope. This makes 11 correlated branches per reset. No student is filtered by its ability to reach an anchor. The expert reference starts each branch at the identical state. Every branch ends at the original 500-step deadline.

- **Final hold** requires the last 100 pre-action states (two seconds) all within ±8° of upright. **Occupancy** is the fraction upright over the branch. Both are angle-based. Report clean and disturbed outcomes together.
- First entry and capture are measured from branch start. Capture is the beginning of the final uninterrupted upright streak when hold succeeds. Missing event times are stored as null. Conditional times average successes only. The `_penalized_s` scores assign the full remaining duration to failures and are descriptive penalties.
- **Paired gains** are right minus left in percentage points. Start with constrained versus continued BC, then check duplicate, copied, shooting, direct and original lift. Inspect `clean`, `perturbed` and `change` in `paired.csv`. Change subtracts the same policy's zero-offset result at the same time before contrasting methods. A gain in change can also come from a worse zero-offset baseline.
- Intervals resample the common fit seeds and entire reset episodes independently, keeping all times, offsets and policies paired. They use 2,000 draws and the 2.5% and 97.5% quantiles. They are exploratory, conditional on one demonstration bank, and unadjusted for multiple comparisons. With fewer than two seeds or episodes intervals are omitted. Inspect per-seed effects, overlap and fallbacks.

## Records, tracking and recovery

The latest report contains `summary.csv`, `by-seed.csv`, `by-episode.csv`, `fits.csv`, `inventory.csv` and study-specific tables. The figures compare outcome rates by perturbation radius and, for diagnostics, expert-action error by state distribution. The zero-radius markers use unperturbed anchors. The automatic gallery uses the largest available B and K with natural support preferred. It shows the first available fit seed and episode zero. Consult all tables for methods and conditions outside the gallery.

W&B groups start with `pendulum-students-diagnostic-`, `pendulum-students-pilot-` or `pendulum-students-test-`. Find the `pendulum-reports-…` run for `motion/*`, `frames/*`, `figures/*`, `clean/*`, `perturbed/*`, `boundary/*`, `probe/*`, `diagnostic/*` or `paired/*` as applicable. Fit runs contain `train/loss`, `train/grad_l2`, `train/val_action_rmse`, `train/val_first_rmse`, saturation, clean and added sample counts and final fit metrics. W&B is optional. Local checkpoints and raw paths stay on disk. Each tracked stage records the run ID and upload status in `tracking.json`.

Keep the whole output tree, the source boundary study, this checkout and the package versions in `manifest.json`. The tree includes source receipts, label arrays and rejection ledger in `data/`, expert paths and cases in `bank/`, training curves, weights and optimizer restart state under `fit/`, and raw paths, actions and outcomes under `eval/`. Outputs use content-checked receipts. A changed input, implementation or environment requires restoring the original settings or a new root. Repeat an interrupted command unchanged with `--resume`. This restores the last saved optimization and sampler state. A resumed fit logs the restored curve to a fresh W&B run.

These commands inspect the diagnostic and regenerate its report using only saved evaluations. Use `--no-figures` for tables alone or `--paper` for [publication export](../results/ICML_FIGURES.md). Identical completed reports are reused.

```bash
out=runs/pendulum-bc-check
python -m experiments.pendulum_students inspect --out "$out"
find "$out" -name FAILED.json -print
python -m experiments.pendulum_students report --out "$out" --resume
```

To mirror an existing report or fit to a new W&B run after a logging outage, use the following commands. These read saved files only and do not render or evaluate again.

```bash
out=runs/pendulum-bc-check
python -m experiments.pendulum_students publish --out "$out" --wandb online
python -m experiments.pendulum_students publish --out "$out" \
  --task fit/diagnostic-n8-s3321 --wandb online
```
