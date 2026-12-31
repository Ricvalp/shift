# Pendulum A and B · Learned dynamics and corrective solvers

These are workstation CPU experiments. They measure whether a world model can recognize and generate physical recovery. They end after replay of the corrective commands. No policy is trained or evaluated.

| Stage | Question | New fits | Inputs |
|---|---|---:|---|
| A | Can the world model predict a known correction and its local derivatives? | 0 | Three frozen ReLU models and archived exact-dynamics corrections |
| B1 | Does targeting the model's replay of the expert help? | 0 | The same three models, both targets, six methods |
| B2 | Does changing only the hidden activations help? | 3 | Standard one-step training with SiLU, Softplus and tanh, then A and B1 evaluations |
| B3 | Does allowing an endpoint tolerance in the solver help? | 0 | Three frozen ReLU models, both targets, compared with hard constrained PATCH from B1 |

## Run from the repository root

Use the existing environment with the same Python, NumPy, SciPy and PyTorch versions as the original fits. The three required archives are `runs/pendulum-full`, `runs/pendulum-learned` and `runs/boundary-full`. The loader checks their manifests, parent receipts, saved array identities, checkpoints, perturbations and original successful commands. The first command below ending in `--plan` does only these checks and prints the design. It does not create an output directory, deserialize network weights or contact W&B.

```bash
source .venv/bin/activate
export WANDB_PROJECT=shift

python -m experiments.pendulum_ab a b1 b2 b3 \
  --profile full --out runs/pendulum-ab --plan

python -m pytest -q tests/test_pendulum_ab*.py
python -m pytest -q scientific_checks/test_pendulum_ab*.py -rs
```

The second pytest command includes numerical, training, solver and simulator checks. Resolve any failures before launching the study.

**Small end-to-end check.** Use the first anchor with eight perturbations and three exact successful corrections. This exercises the full fitting budgets, model loading, solver and reporting paths. Use a separate output directory. Tracking is disabled for this check.

```bash
python -m experiments.pendulum_ab a b1 b2 b3 \
  --profile check --out runs/pendulum-ab-check \
  --workers 4 --resume

cat runs/pendulum-ab-check/report.md
```

Check for zero replication differences, no unexplained missing audits, and a working `motion.html` in each cell. The tiny cohort cannot support performance claims.

**Full study in stages.** Run A first. Read its linked diagnostics and check recognition on the 279 archived labels. Then run the solver stages in the same directory.

```bash
python -m experiments.pendulum_ab a \
  --profile full --out runs/pendulum-ab \
  --workers 4 --wandb online --resume

cat runs/pendulum-ab/report.md

python -m experiments.pendulum_ab b1 b2 b3 \
  --profile full --out runs/pendulum-ab \
  --workers 4 --wandb online --resume

cat runs/pendulum-ab/report.md
```

The command with all four stage names is equivalent. You can also run B1 alone before deciding whether to continue with B2 and B3. Dependencies run automatically. B2 uses only the standard ReLU control from A and B1. B3 uses all three corresponding A and B1 controls. The full graph comprises 15 cells with 453,600 scheduled candidate slots, including unchanged commands, failures and shooting restarts. The solver work dominates. There is one shared writer and at most four worker processes in the commands above.

**Resuming.** Repeat the same command with `--resume`. Completed cells are verified and skipped. A journal entry is committed per start, so an interrupted start can be repeated. The training restart saves optimizer state, sampler state and pending examples every 40 updates and at completion. Preserve the environment, archives and source code until the study finishes. A changed scientific identity requires a new output directory. Never use the same output directory for check and full. A completed cell has a verified `DONE.json`. The root `progress.json` describes the entire graph even when running a subset.

## Protocol

The eight clean expert demonstrations, two validation demonstrations, 50 training anchors, four radii and two directions per anchor come from the original seed 3321. The perturbations and data split are fixed. The same 400 starts enter every solver comparison. Each case uses the first 1, 2, 4, 8, 16, 32 or 64 commands of the available expert window. **B = 64 is primary**, corresponding to 1.28 s. In A, shorter horizons are prefixes of the one 64-action sequence. In B, each horizon has its own solve.

**A.** Apply identical commands and starts to the physical pendulum and each model. Compare the clean expert, perturbed start with unchanged commands, and perturbed start with the verified 64-command constrained PATCH solution from the exact-dynamics study. Only 279 starts have that solution. Use the paired unchanged subset for comparisons with corrected trajectories. The diagnostic includes state and action Jacobians, singular directions, response along the actual change of commands, and the finite effect of changing those commands. The validation episodes provide a separate held-out prediction check. See [the metric definitions](pendulum_ab_diagnostics.md).

**B1.** With expert initial state $x^E$, perturbed state $q$, recorded controls $U^E$ and frozen endpoint map $\widehat F_B$, compare two targets.

- `recorded` uses the recorded physical endpoint $x^E_B$. Continuation moves the target from the model's anchor replay to the recorded endpoint along the local angular branch. This is the original design and starts from a feasible anchor.
- `replay` holds $\widehat F_B(x^E,U^E)$ fixed during transport. It tests cancellation of model bias. Form this target once at the clean expert state, never at the perturbed state.

For each target run unchanged expert commands, bounded LM shooting, direct rollout optimization, fixed action metric transport, PATCH (`lift`) and torque-constrained PATCH (`constrained`). All use the same model, starts, targets, limits and model acceptance rule. The original solver and restart budgets are preserved. Shooting has up to 50 LM iterations with eight batched initializations in fixed order (zero, expert, six deterministic random starts). Other methods have one proposal. Report the first model-valid restart. The zero-start-only counts provide an additional comparison. Their costs still refer to the full batch. No claim of equal computation follows from these counts.

B1 repeats the recorded arm and compares its selected restart and physical decision against the prior learned study. Investigate any differences in `b1-*/replication_differences.json` before interpreting contrasts. The underlying expert replay, solver target and model acceptance target are distinct quantities in the saved records. Within B1 each target is used for both generation and gating. Check both residuals on the same returned commands in `attempts.csv` to see when gate choice alone changes acceptance.

**B2.** Use the archived standard one-step residual ReLU model as control. Change the two hidden nonlinearities only. Each new network uses the same 4–512–512–3 architecture, training normalization, initialization seed, shuffled minibatch stream, Adam settings (learning rate 0.001, weight decay 0.00001), batch 512 and 800 updates. Select the last checkpoint. Softplus uses beta one with no linear cutoff. Frozen rollouts and analytic local Jacobians use float64. Each new model repeats A and both B1 targets. Activation changes affect the fitted map as well as smoothness. A change in solver success alone cannot establish that the derivatives caused it.

**B3.** Compare hard constrained PATCH with `tube` under the same ReLU checkpoint and target. The solver enforces the task's scaled Euclidean tolerance ball within continuation, retaining the torque box and rollout metric. It uses a dedicated constrained projection with feasibility and stationarity checks. Failed local solves remain in the denominator. The [numerical note](pendulum_ab_tube.md) describes the face solver, rank handling and safeguards.

## Scoring and interpretation

The command limit is ±3. At each sampled state the speed envelope is about 9.396 rad/s. The distance is the Euclidean norm of the wrapped angle error and the velocity error divided by $\sqrt{9.81}$. The archived task tolerance is approximately 0.0114361. The model gate checks the commands, predicted speed envelope and endpoint distance to the assigned target. After sealing the model's restart decision, independently replay each accepted sequence from $q$ with RK4 and refined RK45. **Both physical replays must meet the speed envelope and the same tolerance at the recorded expert endpoint**, even for `replay`. Rejections and missing audits never count as recovery. A solver failure alone cannot establish physical infeasibility.

| File | How to read it |
|---|---|
| `report.md` | Main results and links to the diagnostics and pendulum movies, updated after each completed cell |
| `diagnostics.csv` | A and B2 summary means and recognition counts, with per-metric denominators in each cell's `summary.csv` |
| `coverage.csv` | Per horizon, shortest accepted (`first`) and retrospective (`any`) counts. Primary verified recovery uses all starts as denominator |
| `paired.csv` | Both, left only, right only and neither on identical start IDs. Deltas are right minus left in percentage points |
| `joint.csv` | At 64 commands, split the 279 starts by whether the WM recognizes the stored successful label. Count solver rejection, missing audit, physical miss and recovery on each subset |
| `<cell>/starts.jsonl` | Checksummed records including all available candidate torques and model decisions |
| `<cell>/decisions.csv`, `attempts.csv`, `failures.csv` | Solver costs, failure reasons, selected outcomes and every model restart including rejected ones |
| `fit-*/model.pt`, `fit-*/learning.csv` | Frozen B2 checkpoints and training curves |

`strict_accepted` counts selected candidates with **Euclidean** model residual at most $10^{-6}$. The native hard solver uses an infinity-norm check. Use the common task gate for comparing methods. Median errors and benefits condition on accepted proposals with measurements. Their counts are explicit. Positive benefit measures reduced distance to the recorded trajectory relative to unchanged commands at the same perturbed state, at step $\min(4,B)$ or at the end. Model call counts are one-step equivalents, including batches and gate checks. Solver time excludes shared expert target construction, physical audits, reporting and rendering.

Low recognition means the WM rejects many commands already known to work in physics. High recognition and low solver acceptance warrant inspecting the solver's failure reasons. Passing the tolerance gate does not imply an exact solution or a feasible continuation path. High acceptance with low physical recovery indicates poor transfer. `Any` uses retrospective physical outcomes and is an upper bound on choosing among the accepted horizons. Use `first` for the implementable shortest-accepted rule. The results are descriptive for a single seed with repeated, overlapping windows.

## W&B and motion playback

With `--wandb online`, use the printed group `pendulum-ab-full-…` in project `shift`. Each cell has its own run. Look under `diagnostics/`, `validation/`, `wm/`, `recorded/`, `replay/`, `joint/` and `paired/`. Motion clips under `motion/` and `frames/` compare actual pendulum motion and the corresponding predictions. A chooses the lowest archived successful start ID at each radius for every model. B uses the lowest model-accepted ID for each illustrated solver and target, with an unchanged fallback when none are accepted. These clips need not show the same starts across B cells. They never use physical success for selection.

Local `motion.html` supports frame stepping and overlays. Tracking is optional. If an upload failed, check the cell's `tracking.json` and republish its completed local metrics and movies without rerunning the experiment.

```bash
python -m rechunk.recovery.telemetry runs/pendulum-ab/a-standard --wandb online
```
