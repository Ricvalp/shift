# PandaPickCube · Experiment 3

Does a flow-matching policy trained on one successful demonstration recover better after corrective training with privileged differentiable dynamics? The primary comparison is constrained PATCH against CCIL-MS on **autonomous final hold success**. Compare both with equal-update continued BC. Check ordinary PATCH, Direct, matching controls and frozen BC alongside them.

This is a research protocol with its own learner, controls and endpoint. The [64-demonstration baseline](panda.md) and independent website notebooks are separate. No simulator download, learned world model, Peano checkpoint or data transfer is needed. The experiment uses the existing bundled Playground scene and the first successful episode in the small-workspace archive. The task score is specific to this study.

## Peano commands

Run the following on the **Peano login node** after previous jobs using this checkout have finished. The setup script installs into a separate environment. It leaves the existing study environment intact. The pilot has three deliberate submission steps. Each later step uses the saved plan.

### 1. Submit only the replay and derivative audit

```bash
cd ~/shift
module load slurm/slurm/25.05
git pull --ff-only
bash hpc/peano/setup_panda.sh
source .venv-panda-mjx/bin/activate
export WANDB_PROJECT=shift
r=runs/peano/panda-pilot

python -m experiments.panda.study submit --profile pilot --out "$r" --wandb online
```

The audit requests one CPU allocation with eight cores on gpuq. MJX explicitly selects JAX in float64 on CPU. Warnings about missing optional Warp backends are expected. Check progress with the following commands. In a new shell restore the module, environment and variables above.

```bash
squeue --me
python -m experiments.panda.study status --out "$r"
python - "$r" <<'PY'
import json, pathlib, sys
audit = json.loads((pathlib.Path(sys.argv[1]) / 'audit/audit.json').read_text())
print('Passed', audit['passed'], 'Failures', audit['failed_gates'])
for row in audit['ranks']:
    print(row['phase'], row['horizon'], row['rank'], row['max_smooth_relative_error'],
          row['max_relative_error'], row['clipping_switches'])
PY
cat "$r/audit/replay.csv"
```

Wait for the job to complete. Confirm that the audit passed. Review discrepancies at contact and clipping switches even when the smooth checks pass. An audit can finish successfully as a Slurm job and still reject this reference. A failed gate blocks training.

### 2. Fit the base and review the teachers

```bash
python -m experiments.panda.study resume --out "$r" --through collection
```

After these arrays finish, inspect the saved decisions.

```bash
python -m experiments.panda.study status --out "$r"
cat "$r/collection/yield.md"
head "$r/collection/attempts.csv"
```

Each method sees all proposals. Review accepted counts by phase, rank and rejection reasons, and native recovery at 80 and 160 ms. If key pools are empty, diagnose the teacher before spending compute on policy training. Means on each method's own accepted set describe different populations. Successful replay and an accepted MJX endpoint alone say little about the policy.

### 2a. Diagnose the pilot with the expert gripper schedule

Use this branch after a completed pilot collection. The pilot at `b8cc842` produced no PATCH, constrained PATCH or Direct labels. CCIL-MS accepted 9 of 24 proposals. **Pause before step 3.** This diagnostic tests whether the teachers can produce usable labels when the demonstrator controls the gripper.

Run once on the Peano login node with the existing Panda environment. Let all jobs using this checkout finish before pulling.

```bash
cd ~/shift
module load slurm/slurm/25.05
git pull --ff-only
source .venv-panda-mjx/bin/activate
export WANDB_PROJECT=shift

python -m experiments.panda.fixed_gripper submit \
  --source runs/peano/panda-pilot \
  --out runs/peano/panda-fixed-gripper \
  --wandb online
```

Use `plan` in place of `submit` for a read-only preview. Submission verifies the pilot audit, dependencies, inputs and collection files. It schedules one reconstruction task, 12 parallel CPU solver tasks and a dependent report. The output directory must be new. The source stays read-only. No policy is trained. W&B groups the tasks under `panda-fixed-gripper-pilot-<run ID prefix>`.

All four teachers reuse the 24 saved proposal IDs and seven arm commands per prefix step. Replay the expert gripper commands for the four prefix steps and eight correction steps. Recompute the native handoff and unchanged-action baseline for each prefix. Each teacher optimizes 56 arm variables. CCIL-MS keeps the original arm restart draws. The original command limits, solver budgets and scaled endpoint tolerance of 0.0001 apply. Replay every accepted chunk with the full eight-input MJX simulator and check all 53 state coordinates, including the gripper and solver warm start.

After the jobs finish, run the following in the same environment.

```bash
d=runs/peano/panda-fixed-gripper
python -m experiments.panda.fixed_gripper status --out "$d" --verify
cat "$d/report/report.md"
```

Expect 14 completed tasks. If a job failed, inspect the logs and wait for the remaining jobs to exit. Use `python -m experiments.panda.fixed_gripper resume --out "$d"` to submit pending work with the same checkout and environment.

Read the accepted and shared label counts first, then the native recovery gains at steps 4 and 8. The comparison changes both the handoff and the correction variables. It cannot isolate gripper clipping as a cause or establish policy success.

| Output under the diagnostic directory | Interpretation |
|---|---|
| `inputs/s4320/handoffs.csv` | Change in gripper commands, achieved gripper shifts and distance between cube centers at handoff |
| `report/comparison.csv`, `report/decisions.csv` | All 24 proposals per teacher, paired gains and losses, rejection reasons and first rejected integration trials where recorded |
| `report/initial.csv`, `report/initial.json` | PATCH tangent at s = 0 for each prefix direction, with singular values after metric whitening and scaled residuals by state group. Ratios above one exceed the compatibility tolerance. Rank rejection can preclude a residual. |
| `report/transfer.csv`, `report/pools.csv` | Native gains on accepted and common IDs, and available matched teacher pools |

Review these outputs before deciding on training. The diagnostic has no student stage. The original study pins its checkout and environment. Resuming the original pilot after this pull would require restoring its original version.

### 3. Train and evaluate all students

```bash
python -m experiments.panda.study resume --out "$r" --through report
```

Once the report finishes, verify every saved file and read the results.

```bash
python -m experiments.panda.study status --out "$r" --verify
cat "$r/report/report.md"
```

The early status commands should show outstanding tasks. Use `--verify` at the end because it returns a nonzero exit code for an incomplete study. On failure inspect `logs/`, `.attempts/` and the printed Slurm accounting command. After outstanding jobs exit, repeat `resume` through the interrupted stage. Immutable plans pin source, installed package versions, schedule and input hashes. Candidate journals resume proposal by proposal. Completed tasks are checksummed and skipped. A changed checkout or environment requires restoring the original version or starting a new directory. Keep the checkout fixed until the last stage completes.

### Full study after pilot review

```bash
r=runs/peano/panda-full
python -m experiments.panda.study plan --profile full --wandb online
python -m experiments.panda.study submit --profile full --out "$r" --wandb online
```

Repeat the audit review and steps 2 and 3 with this new root. Use `--partition aiq` on initial submission for B200s instead of H200s. The default is four independent FM clients per GPU, with up to 12 concurrent array elements per stage. Override with `--gpu-workers` and `--max-parallel` when creating the run. Label generation uses one CPU process per shard, split by seed and solver family. Ordinary and constrained PATCH share the smooth solve when applicable. Each CPU worker uses the same JAX compilation cache under the user's home directory.

## Protocol

| Setting | Pilot | Full |
|---|---:|---:|
| Fit seeds | 4320 | 4321–4325 |
| Base / additional Adam updates | 1,000 / 500 | 4,000 / 2,000 |
| Learner draws per training time | 2 | 6 |
| Natural + assisted proposals per fit per teacher | 12 + 12 | 36 + 36 |
| Evaluation grid, requested x and y in mm | −8, 0, 8 | −12, −6, 0, 6, 12 |
| Paired draws per setting | 2 | 8 |
| Controlled trials per policy per fit | 54 | 600 |
| Fresh learner starts + clean resets per fit | 6 + 2 | 24 + 8 |
| Teacher shards per fit per solver family | 4 | 12 |

**Timeline.** One command applies four 5 ms substeps. A policy predicts eight commands, applies four and queries again. From the demonstrated snapshot immediately before command t, execute a four-command prefix. Handoff is at q = t + 4. Correct all eight commands from q to q + 8, spanning 160 ms. There is no copied suffix. Use zero-based indices throughout.

| Phase | Training prefix starts | Evaluation start | Evaluation handoff |
|---|---|---:|---:|
| Approach | 40, 54 | 46 | 50 |
| Closure | 66, 69 | 68 | 72 |
| Lift | 84, 98 | 90 | 94 |

**Disturbances.** For every sampled frozen-policy prefix keep its original and one assisted version. Sample a lateral vector uniformly in a disk of radius 12 mm. A damped least-squares inverse of the gripper site Jacobian converts this request and zero requested rotation to a seven-joint setpoint bias. Spread it evenly across the four commands. Leave the finger command alone. Controlled evaluation uses the same procedure with the expert prefix and the grid in the table. The center is an unmodified expert prefix. The grid indexes requested offsets. Actual displacements depend on servo dynamics, clipping and contact and are saved as `shift_mm`. Fresh learner starts and clean resets have separate denominators. All methods within a fit share complete saved handoff states and the same inference noise at every replan. Training and evaluation draw streams are separate.

**Dynamics.** The state contains seven arm angles, two finger positions, cube XYZ, three local cube rotation coordinates, 15 velocities, eight accumulated servo targets and 15 solver warm-start accelerations. The normalized command u updates the setpoint by 0.04 times u with both command and target clipping. The reference commands are measured applied increments divided by 0.04. A fixed local rotation chart uses scalar-first quaternions and rejects the cut at π. The scene has no activation state. The goal is visual and exerts no force. Time determines the policy clock. No previous command is needed to propagate this Markov state.

The derivative audit compares the whole native episode against its recording and MJX, then restarts from each training and evaluation snapshot. It compares both finger contact bits at every physics substep. The full rollout must retain the final hold and stay within 10 mm and 0.15 rad of the native cube pose. Local windows have thresholds of 4 mm and 0.10 rad. Additional checks cover native replay, robot positions, servo targets and the expected contact phase. The audit reports velocity and warm-start differences separately. It does not certify agreement of every solver state.

For one and eight commands, `audit/directions.csv` compares the scaled endpoint Jacobian with centered differences in seeded arm-only and all-channel unit directions. The smooth check requires relative error below 0.01 at two distinct step sizes in the arm direction without a gripper contact or clipping switch. `audit/interior.csv` repeats the all-channel probe with requested finger setpoints 0.2 mm inside the stops. This diagnostic leaves the actual reference and training data intact. At exact servo stops JAX uses a midpoint derivative of clipping. Across a switch a unique local derivative need not exist. Binary contact indicators also do not identify every friction or solver branch. `rank.csv` reports the scaled action Jacobian's singular spectrum before metric whitening. The transport solver can report a different rank after whitening.

**Teachers.** All methods rebuild the anchor by executing the expert prefix and block in MJX from the same native state at t. The MJX query executes the proposed prefix from that state. PATCH continuously changes the prefix commands between these two prefixes. The endpoint equality retains all 53 coordinates, including the servo targets and warm start. The action bound is one in normalized units. The last increment is free because the terminal servo target already encodes the accumulation. The scale is 1 rad for rotary coordinates, 4 cm for fingers and 10 cm for cube XYZ, the corresponding scales per second for velocities, the joint and finger scales for servos, and 50 times the velocity scales for warm starts.

| Arm | Additional training examples |
|---|---|
| Frozen FM | No updates |
| Continued BC | Clean demonstration windows only |
| PATCH | Smooth horizontal lift in the joint rollout and action metric |
| Constrained PATCH | Reuse the smooth result or restart with the bounded solver on eligible bound failures |
| Direct | Constrained optimization of rollout and action deviation from the expert |
| CCIL-MS | Bounded multistep shooting with analytical MJX Jacobians, up to 8 restarts of 50 LM steps |
| Copied targets | Disturbed observations with expert commands on constrained PATCH IDs |
| Duplication | Corresponding clean expert windows on the same IDs |
| Shared PATCH and Shared Direct | Two policies using the exact intersection of ordinary PATCH and Direct IDs |
| Paired constrained PATCH and Paired CCIL-MS | Two policies using their common accepted IDs |

Shooting starts with expert commands, then zeros, then seeded uniform commands. BVLS roundoff handling only restores an explicitly active face within four float64 epsilons. This is logged and limited to Panda. Every method rejects negligible initial drift, nonimproving corrections and endpoints outside a scaled infinity-norm tolerance of 1e-4. Accepted controls undergo an independent MJX replay. Native error gains compare corrected and unchanged expert commands from the same disturbed state at four and eight commands, excluding warm start. They never select training examples.

**Learning.** Use the 143 complete windows from episode zero. Each student receives the native observation after the proposed prefix, paired with the teacher's commands. The 51 inputs encode the cube, initial XY, goal, time, robot position, velocity, accumulated targets and two columns of the cube rotation. No simulator derivatives, solver history, future demonstration or teacher call enters policy inference. The FM network uses a 128-wide context and a velocity field with two 256-wide hidden layers. Sampling integrates 12 Euler steps. Adam uses learning rate 0.001, batch size 256 and gradient clipping at norm one. Each post-training arm clones the final frozen parent, keeps clean normalization and restarts Adam with paired random streams. Half the batch is clean and half comes from the added pool. Continued BC uses clean data for both halves. An empty pool explicitly falls back to continued BC. Report operational rates including substitutions and flag any comparison restricted to nonempty fits.

**Evaluation.** Native MuJoCo determines success on all handoffs. The cube center must stay within 3 cm of the target at all 11 command frames of the final 0.2 s, and the trajectory must remain valid. Record bilateral compressive finger contact, lift above 10 cm, drop to 5 cm or below after lift and inherited contact or lift separately. Phase-balanced controlled success is primary. Report paired percentage-point differences and descriptive 95% Student t intervals across fits. The many draws within a fit share one policy. Five training seeds on one reference do not establish robustness to new demonstrations.

## Outputs and W&B

- `audit/` contains the reference, contact masks, scaled ranks and derivative checks. Read `audit.json` before advancing.
- `base/s*/` contains the parent weights, losses, all proposal and handoff snapshots. `teacher/` preserves solver journals. `collection/` contains the paired bank, per-attempt diagnostics and yield table.
- `student/s*/<policy>/` contains weights, normalization, exact added pairs when applicable, trial outcomes, native paths and a replay at the largest requested positive x shift and zero y during closure, draw zero. The movie includes the expert lead-in and disturbed prefix. It is chosen without consulting the result.
- `report/` independently checks starts, training IDs, added examples and trial scores. Read `report.md`, `summary.csv`, `paired.csv`, the seed-level files, `grid.csv` and three recovery maps.
- In W&B, filter the `shift` project by group `panda-<profile>-<first 12 plan ID characters>`. Check `audit/passed`, phase-specific `labels` metrics, `training/flow_mse`, `native/controlled/success`, `motion/closure`, and the report's `hold`, `paired` and `figures/hold-*` panels. Check local `tracking.json` files for upload failures.

Rendering runs separately so an unavailable EGL driver cannot discard policy results. Missing movies appear in the report. To render a saved playback on a machine with a working GL backend, choose a **new output outside the verified study**.

```bash
MUJOCO_GL=egl python -m experiments.panda.playback \
  "$r/student/s4320/constrained/closure.npz" --out /tmp/panda-closure.gif
```

## Local integration checks

The CPU fixture includes an extra known joint perturbation and tiny budgets to exercise successful, rejected and empty training pools. Its scores are software checks only. It has no Slurm or W&B mode.

```bash
uv venv --python 3.11.11 --seed .venv-panda-mjx
source .venv-panda-mjx/bin/activate
uv pip install --torch-backend cpu -r experiments/panda/requirements-mjx.txt 'torch==2.7.1+cpu'
uv pip check
export JAX_PLATFORMS=cpu MUJOCO_GL=disable PANDA_GL=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_panda*.py tests/test_peano_dispatch.py scientific_checks/test_panda*.py -rs
python -m experiments.panda.study run --profile smoke --out runs/panda-smoke --through report
python -m experiments.panda.study status --out runs/panda-smoke --verify
```

For software rendering with an installed OSMesa library set `PANDA_GL=osmesa`. Use `--no-video` at run creation to omit movies. For a local study interrupted between stages use `run --resume --out <root> --through <stage>`. Local execution uses a single CPU process and the same task implementations as Peano.
