# Experiments 1A and 1B

These independent studies investigate how well corrections transfer from predicted to real dynamics. Both use local simulation and save physical animations, raw trajectories and checkpoints. Neither reads Push-T data or accesses Peano. No network connection is needed for the experiments themselves. Online tracking sends metrics, settings and media to W&B.

## Running from the repository root

Use the project's Python 3.11 environment with the pinned Torch build for your machine. The workstation environment uses CPU Torch. For a fresh install use the [phase-one setup](../RUN_PHASE1.md). Install the optional tracking dependency on each new machine.

```bash
source .venv/bin/activate
python -m pip install -r requirements-wandb.txt
python -m pip check
export WANDB_PROJECT=shift
wandb login
```

If already authenticated, skip login. Set `WANDB_ENTITY` to choose a team. Replace `--wandb online` with `--wandb offline` to keep W&B records under `runs/tracking/wandb/` for later synchronization, or `--wandb disabled` for local files alone. Local visualizations are always generated.

### First run

```bash
python -m rechunk recovery pendulum --profile pilot --out runs/pendulum-pilot --workers 4 --wandb online --resume
python -m rechunk recovery pushing --profile pilot --out runs/pushing-pilot --wandb online --resume
```

The pilots exercise all solver and student families on small samples. Use them for inspection and development. Open **`motion.html`** in either output directory. Each completed condition also has its own `motion.html`, available while other conditions run. See the [interactive playback controls](playback.md).

### Full experiments

```bash
python -m rechunk recovery pendulum --profile full --out runs/pendulum-full --workers 4 --wandb online --resume
python -m rechunk recovery pushing --profile full --out runs/pushing-full --wandb online --resume
```

These are large sweeps. The complete Pendulum command runs 61 conditions and processes 24,400 perturbed starts including repeated starts across conditions. Each start covers seven horizons. To run just the main comparison first, use

```bash
python -m rechunk recovery pendulum --profile full --out runs/pendulum-full --workers 4 --wandb online --resume --only exact ccil-n8-expert
```

The unrestricted full command then verifies and skips completed work. For a computer with a compatible CUDA PyTorch build, append `--device cuda` consistently to commands using the same output directory. CUDA is for training and pushing policy inference. Dynamics used for corrections and physical evaluation stay on CPU in float64. `--workers` controls independent CPU processes over Pendulum starts only. It defaults to one. Each process loads the frozen models, so reduce this count if memory is tight.

### Planning, splitting and repeating

```bash
python -m rechunk recovery pendulum --profile full --out runs/pendulum-full --plan
python -m rechunk recovery pushing --profile full --out runs/pushing-full --plan
```

- `--plan` prints resolved settings and zero-based condition indices without training, simulation, tracking or file creation. `--config custom.json` overrides named profile settings, with a nested merge for `solver`. Use a separate output directory for each change. The configuration is in [cli.py](../rechunk/recovery/cli.py).
- `--only base` prepares the common demonstrations, base checkpoint, and shared inputs. `--index N` then runs just one numbered condition. Prepare the base before running indices in separate processes with `--resume`. Each stage has its own exclusive lock. Avoid concurrent writers to the same stage. A lock conflict stops that invocation. Rerunning the same command with `--resume` verifies completed stages and rebuilds the summary. No scheduler is invoked.
- A single invocation uses one fit seed (3321 by default). Repeat with `--seed` and a fresh output directory for each independent fit. For a different data pool also vary `data_seed` via JSON. Keep the two sources of variation distinct. Report results per seed. Multiple windows or student draws do not make independent training runs.
- The full design uses all 400 starts in every Pendulum condition. To shorten an exploratory grid, for example use `{"grid_anchors": 2}` with the full profile. Only `exact` and `ccil-n8-expert` then use the larger bank. Compare conditions using `matched.csv` in that case. Reducing the bank is a separate protocol.
- `--resume` binds to the same source hash, settings, dependencies, device, inputs and parent receipts. Completed conditions are checked for corruption. Model fits restore checkpoint state. Teacher work resumes from a per-start or per-proposal journal. Unfinished evaluation or rendering can be repeated. `progress.json` records which conditions entered the most recent combined report.

## 1A · Pendulum

See [dynamics, controller and datasets](pendulum_model.md) for all equations, initial conditions, controller details, validation and implementation differences from CCIL. This is a local adaptation of the lab's [feasibility protocol](https://github.com/personalrobotics/il-supervision-benchmarks/blob/main/docs/studies/recovery-feasibility.md) and [learned recovery protocol](https://github.com/personalrobotics/il-supervision-benchmarks/blob/main/docs/studies/recovery-learned.md). The default generates fresh starts from the original distribution. The authors' historical initial values are optional. Published success numbers are external reference points.

| Setting | Pilot | Full |
|---|---|---|
| Dynamics training blocks | 8 | 8, 20, 50, 80, 500 |
| Collection | Expert, noise standard deviation 0.3 | Expert, noise 0.1 and 0.3, random segments |
| Models | Exact, CCIL-style, ordinary MLP, multi-step MLP | Same |
| Dynamics hidden width and steps | 128 and 200 | 512 and 800 |
| Clean BC demonstrations and epochs | 8 and 50 | 8 and 100 |
| Horizons | 1, 8, 32, 64 | 1, 2, 4, 8, 16, 32, 64 |
| Anchors × radii × directions | 3 × 2 × 1 | 50 × 4 × 2 |
| Shooting restarts and iterations | 3 and 15 | 8 and 50 |
| Bootstrap checks of the clean eight-demo CCIL model | 1 | 4 |

### Recovery procedure

1. Fit behavioral cloning (BC) once on the eight clean demonstrations. Freeze it and the two validation episodes for the whole study. Scale angle by 1 radian and angular velocity by the square root of 9.81. Compute τ as the 95th percentile of each validation state's distance to the closest training state, accounting for angle wrapping.
2. Choose common anchor indices with enough real future for the longest horizon. Draw directions uniformly on the scaled unit circle with radii 0.5 and 2 times τ in the pilot or 0.5, 1, 2 and 4 times τ in full. Retain the draw count. Require angular speed within 1.5 times the maximum absolute speed of the clean training set. Set ε = 0.1 τ. Independently test whether a one-step recovery is impossible using a Lipschitz bound over a dense action grid.
3. At each horizon ask whether the same recorded expert endpoint can be recovered. Replay the expert controls unchanged from the perturbed start. Compare against bounded Levenberg–Marquardt shooting, direct constrained rollout projection, transport with a fixed action metric, and ReCHUNK's rollout metric. Use a separate one-step CCIL-style disturbed-action predecessor diagnostic on each anchor. That diagnostic changes the initial state, so it has its own table.
4. Save every shooting restart, in order from zero, demonstration, then seeded uniform actions. Use the same starts across models. Shooting uses a tanh box transform and analytic discrete sensitivities with a damped thin SVD, replacing finite differences in the reference implementation. The geometric solvers enforce a stricter local equality to scaled component tolerance 10⁻⁶, including a fixed winding choice. A lift that leaves the action box is rejected. This can matter on saturated demonstrations. A solver rejection alone does not establish physical infeasibility.
5. The model accepts a finite candidate with bounded commands, speed inside the envelope, and predicted terminal distance at most ε. Independently replay the identical actions under the physical system and refined RK45. Require the envelope and endpoint tolerance under both. Failures of the audit are recorded separately. No physical score enters learned-model acceptance.
6. Continue under frozen BC. Measure the gain in upright steps over BC alone, on the same initial state and remaining time. Count the pre-action state within 8° of upright. The final 100-step hold is unavailable if fewer than 100 steps remain. Each rejected attempt falls back to BC with zero operational gain. A useful recovery passes physical replay and gains at least one upright step. This study tests a frozen policy, with no Pendulum student post-training.
7. For the clean eight-demo CCIL condition, bootstrap training episodes for independent check models. Select the earliest horizon and restart with a valid model endpoint and positive predicted upright-step benefit for every check model. The generator is excluded from that vote. Only then assess the selected set against exact replay. Other conditions leave selection statistics empty.

### Comparing the solvers

The two new tasks are fully observed Markov systems. Every command in the correction block can vary. The shared lift integrator uses a rank-revealing weighted factorization, embedded integration error checks, a mixed state/action derivative, and bounded nonlinear repair. The rollout metric stacks the pre-action state and action, normalized by fixed physical scales, with equal weights over the block. The direct baseline uses the same stacked rollout objective and checks full endpoint feasibility and box-aware KKT stationarity. See [the adapter](../rechunk/recovery/transport.py) and [solver notes](geometry.md).

For Pendulum a learned model can miss the recorded endpoint even under expert actions. The lift starts at the feasible model replay and moves both the perturbed initial state and target along straight paths to the requested pair, using the shortest target angle difference. The target drift enters the endpoint tangent equation. For pushing the target stays at the model's expert replay, and the lift interpolates **prefix commands**, differentiating the resulting states. Physical audit always uses the expert simulator trajectory.

### Reading Pendulum outputs

- `coverage.csv` counts starts recovered at any horizon using the first model-valid restart at that horizon. `expanded_starts` also requires the one-step infeasibility check to pass. `any_restart_recovered_starts` is an optimistic retrospective statistic. `failed_replay` and `valid_candidates` use all candidates, including every shooting restart. Check `unavailable_audit` before computing fractions.
- `summary.csv` and `matched.csv` give one observation per method, start and horizon. `model_valid` measures construction yield. `valid_given_model` is the conditional replay success rate. `helped` is the useful fraction over all attempts. `operational_gain` includes zero for rejection. `benefit_given_model` covers accepted candidates. Columns ending in `_n` count measured values. `by-radius.csv` stratifies the same comparison. `all-restarts.csv` includes every candidate.
- `bank.json`, `attempts.csv` and `candidates.jsonl` preserve the start, ordering, controls, rejection details and replay results. `one-step-ccil.csv` records the synthetic predecessor diagnostic. `reasons.csv` separates numerical failures from missed tolerances. The per-method movies prioritize the longest model-accepted segment with ties broken by start and restart order. A rejected candidate shown for diagnostic purposes is labeled in the file name.

### Constrained PATCH with learned pendulum dynamics

This 1A comparison uses the completed `base`, `exact` and `ccil-n8-expert` directories from the full CPU run. The separate [runner](../experiments/pendulum_learned/) verifies the archived data, start bank, dependencies, code compatibility, parent receipts and file checksums. It leaves the original sweep and the active pushing runs unchanged.

Run from the workstation repository root.

```bash
source .venv/bin/activate
export WANDB_PROJECT=shift
python -m experiments.pendulum_learned \
  --source runs/pendulum-full --out runs/pendulum-learned \
  --profile full --workers 4 --resume --wandb online
cat runs/pendulum-learned/report.md
```

- Append `--plan` for read-only input verification and work estimates. For an optional integration check use `--profile check --only ccil --out runs/pendulum-learned-check` in place of the full profile and output arguments. That runs all seven horizons on the first archived anchor's eight starts. Keep this check separate from full results.
- To stage the full run, append `--only ccil` and later repeat the original command. Resume verifies completed models, restores unfinished fits and skips journaled starts. The overview updates after each model. Tracking defaults to disabled. A resumed partial model gets a fresh tracking session.
- The CCIL-style cell imports its frozen checkpoint and the archived 33,600 baseline attempts. Its new journal holds only the 2,800 constrained attempts. The other cells train standard and multistep WMs with seed 3321 and 800 updates each, then run all six methods. The common data consist of eight clean demonstrations and two held-out demonstrations. There is no student training, extra interaction for WM training or bootstrap voting in this comparison.
- Each teacher gets the same 400 perturbations and recorded expert endpoint for every B in 1, 2, 4, 8, 16, 32, 64. D=C=S=3. Constrained PATCH follows the moving target described above and enforces the torque box during prediction and repair. Shooting retains the original eight ordered restarts with a maximum of 50 iterations each. The method budgets differ. The analytic gravity sweep and fixed model-replay target remain separate experiments.
- In `coverage.csv`, `accepted` counts starts passing the WM gate. `recovered` requires the first accepted restart at a given horizon to pass both physical replays. `any` pools horizons retrospectively, `multi` excludes B=1, `first` commits to the shortest model-accepted horizon, and `h64` fixes the prior student-training horizon. `useful` further requires a positive upright-frame gain over the archived frozen BC control. The original batch-specific counts remain in the per-model attempt table. Missing audits are identified separately.
- Read `paired.csv` for wins, losses and percentage-point gains against shooting and ordinary PATCH. `episodes.csv` shows sensitivity to leaving out a source demonstration. The 400 starts share 50 anchors from eight demonstrations. Treat the results as a comparison on this bank. Policy improvements would require a separate training experiment.
- W&B logs `recovery/any/constrained/recovered`, `paired/any/vs_shooting/gain_pp`, their `h64` counterparts, validation errors and pendulum videos under `motion/`. Local `learned-*/motion.html` files show held-out predictions and the longest jointly accepted example for constrained PATCH and shooting, breaking ties by start ID. Where no common example exists, each available method shows its own longest accepted example. Selection ignores physical outcomes.

### Paired torque sensitivity test

After completing the full Pendulum `exact` stage, run the [separate comparison](../experiments/pendulum_torque.py) from the repository root.

```bash
WANDB_PROJECT=shift python -m experiments.pendulum_torque \
  --source runs/pendulum-full --out runs/pendulum-torque4 \
  --workers 4 --wandb online --resume
```

This tests ReCHUNK with exact dynamics. The original demonstration, frozen BC, normalization by 3, 400 starts, endpoint tests, and numerical tolerances stay fixed. Only the lift and execution of its corrective commands get the wider ±4 range. The script verifies the ±3 reference and hashes its own source separately so the original study remains resumable. Use `--plan` to validate inputs without execution.

Read `summary.csv` for paired gains and losses. The `any` row counts each start once across horizons. `gained_within_3` counts newly recovered starts with at least one successful returned sequence within ±3, even though the path used to construct it could exceed ±3. `pairs.csv` stores peak torques, errors, and upright-step gains. The one-step lower bound decreases conservatively by the action Lipschitz bound times the extra unit of torque. In `motion.html`, the ±3 panel shows the frozen BC fallback when the original solver rejected a correction. Keep this sensitivity test separate from comparisons where every method has the same torque budget.

## 1B · Differentiable planar pushing

[Simulator and model notes](pushing_model.md) describe the compliant T geometry, goal, contact law, analytical derivatives and the two learned predictors. This task uses a velocity-controlled disk and a rigid T made of nine overlapping circular plates. The exact condition uses the same discrete physics as the evaluator. Standard and geometry-aware multi-step conditions replace the teacher's transition and Jacobian. The improved model changes both features and loss. Isolating those changes would require an additional ablation.

| Setting | Pilot | Full |
|---|---|---|
| WM episodes, training and validation | 32 and 8 | 128 and 32 |
| WM updates | 1,500 | 10,000 |
| Policy demonstration | 1 | 1 |
| Base and post-training updates | 1,500 and 750 | 5,000 and 2,500 |
| Transformer width and blocks | 64 and 2 | 128 and 3 |
| Prefixes per condition | 12 | 96 |
| Controlled grid and repeated draws per point | 3 × 3 × 3 | 7 × 7 × 8 |

- The policy is a conditional flow-matching transformer. It predicts 16 commands, executes 4, then replans from the physical state. Training uses AdamW with learning rate 0.0003, a final EMA with coefficient 0.99 and eight Heun steps at inference. The base checkpoint generates identical natural and perturbation-assisted prefixes for every model. The assisted offset is uniform in a disk of radius 0.025 m/s before clipping.
- The teacher changes eight actions and appends the remaining expert suffix. Its predicted endpoint must improve on the unchanged commands, satisfy the solver, and retain the numerical endpoint match through the suffix. The physical screen starts from the actual prefix and measures benefit at four and eight steps. Never use these outcomes to choose labels. Teacher statistics are separate for the two proposal conditions. Student training pools their accepted examples.
- Every student starts with the same base weights and EMA. Reset the optimizer and match total updates. Half of each augmented batch comes from the demonstration and half from the added pool. Compare the frozen base, continued BC, duplication matched to lift source frequencies, expert commands copied to lift queries, fixed metric, direct projection and ReCHUNK. The paired direct and paired lift arms use the intersection of accepted IDs with identical row sampling. A zero-yield arm uses continued BC and is marked as a fallback. An empty intersection makes the paired contrast unavailable.
- Evaluate from reset and from shared natural and controlled handoffs. The latter add a constant 2-D velocity offset to four expert commands at approach, contact and rotation. Use matched inference noise and score only from the handoff onward. Success requires simultaneous object translation error ≤ 2 cm and wrapped rotation error ≤ 0.15 rad, at any post-handoff frame. Report final success separately. All policies act without access to the teacher.
- Read `policy.csv` for closed-loop scores, `summary.csv` for acceptance and physical benefit, `physical.csv` for each attempt, and `paired.csv` for common accepted teacher inputs. Rejected labels use the unchanged continuation in the screen. The `accepted_` metrics isolate corrections from those fallbacks. Read `evaluation.csv` with the per-policy `eval-*.npz` trajectories, `handoffs.json` and `proposals.json`. Results address this fixed reference and goal. The grid measures robustness to local deviations.
- A reduction in full-state error can come entirely from pusher motion. Check `handoff_translation_benefit_m` and `handoff_rotation_benefit_rad` for the T alone after four correction steps. Positive values mean the realized T is closer to the expert than under the unchanged commands. The corresponding `end_` fields measure the eighth step. The `prediction_error` fields compare predicted and realized motion under the same commands.
- The movies show the prefix, block and recorded suffix. The correction examples prefer model acceptance, a reference window with contact, then a prefix near step 26. The student examples show the first reset draw and the first draw with zero x offset and the largest positive y offset per phase. Recovery maps are available as `recovery.png` and `recovery.pdf`.

### 1B shooting comparison

Use the workstation, from the repository root. This is the compliant pushing study with a single policy demonstration. The original commands without `--shooting` retain the nine-policy design. The extension adds a fourth teacher and three student fits per dynamics condition.

**First run the numerical checks and the pilot.** The checks include a small temporary fit, real contact derivatives, model and simulator rollouts, media generation and a resume test. They disable tracking. The pilot uses W&B.

```bash
source .venv/bin/activate
export WANDB_PROJECT=shift

python -m pytest -q scientific_checks/test_pushing_shooting.py

python -m rechunk recovery pushing --shooting --profile pilot \
  --reuse-from runs/pushing-pilot --out runs/pushing-shooting-pilot \
  --wandb online --resume
```

Check `progress.json` for an empty pending list and inspect `teacher-comparison.csv`, `policy-comparison.csv` and `motion.html` in the new output. Each of the exact, standard and multistep directories should have 24 proposals × four teachers, 12 policies including the base, and the same two new comparison tables for just that condition. Inspect `available` and shared label counts before interpreting the matched results.

**Then run the full comparison for the original seed.**

```bash
python -m rechunk recovery pushing --shooting --profile full --seed 3321 \
  --reuse-from runs/pushing-full --out runs/pushing-shooting-3321 \
  --wandb online --resume
```

`--reuse-from` verifies the original manifests, dependency versions, stage identities, parent links and file hashes. It copies the demonstration and dynamics datasets, frozen base and learned WM checkpoints, training records, proposals and test handoffs. The original run stays untouched. All teachers, physical audits, student fits and policy evaluations run again so timings and comparisons come from the same study. Each full condition has 192 proposals × four teachers and 1,176 controlled trials per policy. To preview either command and verify the source without creating files, add `--plan`. To resume, use the same command, source and code revision. On a new installation without a saved baseline, omit `--reuse-from` to fit the base and WMs from scratch in the new directory.

**Replicate after reviewing seed 3321.** Keep the code, environment and data seed fixed. This Bash loop changes the fit seed, including proposal and deployment noise. Each seed has its own new base and learned WMs.

```bash
(
  set -e
  for seed in 3322 3323 3324 3325; do
    python -m rechunk recovery pushing --shooting --profile full --seed "$seed" \
      --out "runs/pushing-shooting-$seed" --wandb online --resume
  done
  python -m experiments.pushing_seeds runs/pushing-shooting-{3321..3325} \
    --out results/pushing-shooting-five-seeds
)
```

The summary command requires completed full runs and a fresh report directory. It verifies source receipts and writes `sources.json`, `seeds.csv` and `summary.csv`. Each fit receives equal weight. The reported difference is PATCH minus the comparator, as a fraction. The sample standard deviation across paired differences stays blank with fewer than two available fits. Missing comparisons retain their seed IDs. The five fits still share one reference and goal.

The [replanning study](pushing_horizons.md) uses these five full fits to compare two, four and eight commands per policy call. Its second stage regenerates the data and trains with eight-command prefixes.

#### What changes in 1B

- **Solver.** [Bounded single shooting](../rechunk/recovery/shooting.py) is a CCIL-inspired adaptation. It optimizes the eight two-dimensional commands from the same model-predicted state as PATCH. It minimizes squared scaled terminal residual with a damped least-squares step, using the full discrete endpoint Jacobian. Bounds of ±0.25 m/s per component are enforced inside the subproblem. There is no penalty for deviating from the expert along the way. Direct projection still minimizes rollout displacement subject to terminal equality.
- **Budget and selection.** Both profiles allow eight starts and 50 trial steps per start, configurable via `restarts` and `lm_steps` in JSON. Start with the demonstrated block, then zeros, then six independent uniform blocks. The random stream is keyed by fit seed and proposal ID across models. The first model-feasible endpoint wins. Subsequent rejection by the shared label checks ends that proposal. Neither the ground-truth audit nor the subsequent policy score selects a restart. In the learned conditions the target is the WM replay of the expert prefix and block.
- **Common checks.** All teachers skip negligible drift and unchanged blocks already within the componentwise tolerance. A candidate must satisfy all eight scaled endpoint coordinates to 10⁻⁶ including the unwrapped angle, improve the wrapped full-state distance, respect the command bounds and pass the expert suffix check. The original skip rule used the wrapped Euclidean distance alone. The extra componentwise test avoids treating an already feasible expert block as a failed shooting correction.
- **Post-training.** The `all` comparison uses `ReCHUNK` (PATCH) and `Shooting`, each with its own accepted labels. The `matched` comparison uses `Matched PATCH` and `Matched shooting` on identical sorted IDs, queries and suffixes. The original `Paired lift` and `Paired direct` retain their separate intersection. Within each fit the optimizer reset, base weights, sampling seeds, minibatch mix, update budget and evaluation noise are shared. If an arm has no labels, it uses continued BC and its comparison is marked unavailable.

#### Reading the outputs

- `teacher-comparison.csv` splits natural and assisted proposals and also reports their pooled results. The `all` rows measure acceptance and mean solver work over **every proposal**, including failures and zero work for skipped starts. The reported gains and fractions helped use only accepted labels in the indicated pool. The `matched` rows isolate label quality on the shared set. `handoff_benefit` is physical improvement at step four, `end_benefit` at step eight. Check the T-only translation and rotation fields alongside the full state. The original `summary.csv` also reports gains with unchanged fallback on rejected proposals.
- `physical.csv` includes solver seconds and one-step equivalents for forward and Jacobian calls, counting internal checks and all attempted starts. Shared preprocessing, post-solver label checks and physical replay are excluded. Solver budgets differ, so use the cost measurements alongside yield. `restarts.csv` has the ordered attempts, their termination reasons and selection flags. `shooting-paired.csv` gives the detailed shared teacher metrics. These files live inside each dynamics directory.
- `policy-comparison.csv` gives paired rates, differences, wins, losses and ties for both any-frame and final success. Start with `type=controlled` and inspect `natural` and `nominal` separately. Positive differences favor PATCH. `policy.csv` retains all 12 rows per condition.
- W&B run names start with `pushing-shooting-<profile>`. Look under `comparison/teacher` and `comparison/policy`, plus `figures/recovery`. Watch `motion/shooting-shared-correction-*` for one common accepted example when available. `motion/shooting-all-*` and `motion/shooting-matched-*` compare the expert, continued BC, PATCH and shooting in task space. The same clips appear locally in `motion.html`.

## Logs and reproducibility

Each root holds `manifest.json`, the shared `base/`, one directory per condition and combined CSVs. The frozen model checkpoints, optimizer state, histories and source fingerprints stay local. Keep the full directory, source revision including any uncommitted changes, and dependency versions together. Review before promoting to `results/final/`. No automatic selection of the best-performing runs occurs.

The W&B group name combines task, profile and run identity. Each base and each condition has one run per invocation. Inspect `wm/`, `post/`, `validation/`, `correction/`, `coverage/` or `policy/`, and `motion/` for GIFs, `frames/` for snapshot comparisons and `figures/recovery` for the policy map. Jacobian errors compare scaled endpoint derivatives along each model's own path under identical actions. The pushing report also excludes the known tool translation in its object-only derivative metrics. Relative errors are blank when the true derivative is effectively zero. The physical response error compares the change caused by replacing expert actions with the model's predicted change, accounting for the angular branch cut.

Local files remain available if telemetry fails. Check `tracking.json` in each cell. A new W&B session starts on each resumed partial stage. To send a completed stage's saved metrics and media to a new run without rerunning training or simulation, use

```bash
python -m rechunk.recovery.telemetry runs/pendulum-pilot/ccil-n8-expert --wandb online
```

## Preliminary checks

```bash
python -m pytest -q tests scientific_checks/test_pendulum_data.py scientific_checks/test_pushing_data.py scientific_checks/test_recovery.py
```

The new scientific tests use small controlled fixtures for gradients, angle wrapping, data boundaries, paired cohorts, one-update training, exact replay, resumption, rendering and the parallel worker path. W&B tests use a local mock.
