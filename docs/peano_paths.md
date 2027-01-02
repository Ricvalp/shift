# Peano · Pushing horizons, new motions and pendulum replication

[Experiment tracker](../EXPERIMENTS.md) · [Cluster setup](peano.md) · [Pushing methods](peano_pushing.md) · [Pendulum protocol](peano_pendulum.md)

We are testing whether the final success of an autonomous flow-matching policy depends on the correction length and on the demonstrated motion. The original task reached about 98% success at the largest training radius in the [previous study](../results/PUSHING_CONSTRAINED_REFIT_REVIEW.md). The new pushing comparisons are development experiments. The independent pendulum replication tests the earlier [late stabilization result](../results/PENDULUM_COVERAGE_REVIEW.md) with fresh demonstrations and resets.

## Run on the Peano login node

Start from an idle checkout. Workers check the source and environment against the plan, so keep the checkout unchanged until running jobs have finished.

```bash
cd ~/shift
module load slurm/slurm/25.05
git pull --ff-only
source .venv/bin/activate
export WANDB_PROJECT=shift

# Read-only previews
bash hpc/peano/paths.sh plan pilot
bash hpc/peano/paths.sh plan pendulum

# Submit the five pushing pilots and five independent pendulum banks
bash hpc/peano/paths.sh submit pilot
bash hpc/peano/paths.sh submit pendulum
```

These batches can run together. Each pushing plan has its own CPU reference check, GPU base fits, CPU corrections, GPU policies and CPU report. Slurm starts each stage after the previous one succeeds. The wrapper packs up to 16 independent CPU workers or four clients on one H200. Its concurrency cap per array is one allocation for each pilot, two for each full plan. Each pendulum dataset uses CPU only. Across all plans the caps add up.

```bash
squeue -u "$USER"
bash hpc/peano/paths.sh status pilot
bash hpc/peano/paths.sh status pendulum

# After each group finishes
bash hpc/peano/paths.sh verify pilot
bash hpc/peano/paths.sh verify pendulum
```

`verify` requires all receipts and rehashes the artifacts. For `pilot` and `lengths` it also prints the comparison across prediction lengths. For `pendulum` it prints the five-dataset comparison. Run these once per completed group. Inspect each pushing `reference/audit.json`, `reference/motion.html`, `report/report.md` and `report/motion.html`. Check the teacher coverage, rejection counts, finite training curves, disturbance clipping, inherited collisions and empty-label fallbacks. Pilots check execution and pairing. Use the full profiles to estimate success.

**Stop for pilot review.** After reviewing all five pilots, submit the two original-motion plans for the length comparison, then the three additional motion plans. They are independent. If scheduling them together, the combined cap for these five plans is ten simultaneous GPU allocations during their policy stages.

```bash
bash hpc/peano/paths.sh submit lengths
bash hpc/peano/paths.sh submit maneuvers

# Once each group completes
bash hpc/peano/paths.sh verify lengths
bash hpc/peano/paths.sh verify maneuvers
```

The wrapper skips existing run directories. If submission was interrupted, repeat the group command to submit any missing directories. For an incomplete directory, inspect its logs, wait for that plan to leave the queue, then resume it individually. For example,

```bash
python -m experiments.peano status runs/peano/paths-pilot-passage-h32
python -m experiments.peano resume runs/peano/paths-pilot-passage-h32
```

After both full groups finish and verify, follow the [held-out pushing confirmation guide](peano_confirmation.md). Keep this checkout unchanged until then.

## Pushing design

| Full group | Plan under `runs/peano/paths-full-` | Prediction H | Correction B | Demonstration and outcome |
|---|---|---:|---|---|
| lengths | `original-h16` | 16 | 8, 12, 16 | Original 96-command push, final pose |
| lengths | `passage-h32` | 32 | 16, 24, 32 | Same original push, both ordinary final pose and collision-free crossing |
| maneuvers | `s-curve-h32` | 32 | 16, 24, 32 | T center moves to both sides of the goal chord |
| maneuvers | `switch-h32` | 32 | 16, 24, 32 | Crossbar contact, release, then stem contact |
| maneuvers | `double-rotation-h32` | 32 | 16, 24, 32 | Two clockwise turns separated by a settled pause |

The pilot uses the same five plans with the prefix `paths-pilot-`. Each plan has one demonstration. Each new scripted motion lasts 144 commands. The [velocity schedules, sampling times and goals](../rechunk/recovery/pushing_paths.py) are fixed using only the nominal dynamics. The three new goals use the corresponding nominal final pose rounded to centimeters and hundredths of a radian. The CPU reference stage verifies contact, action bounds, replay, settling and the claimed motion before training. In the three new motions we score final pose. A student can take a different route to the same pose. Use the saved time-aligned tracking errors to examine deviations.

A policy predicts H velocity commands and executes K=4 before replanning. After a four-command prefix starting at t, the teacher corrects the first B commands at q=t+4, targeting the demonstrated state at q+B. For B less than H the remaining H−B commands are the untouched demonstration suffix. All teachers use the same exact differentiable planar plant, terminal tolerances, standard geometry where applicable, and ±0.25 m/s component bounds. Ordinary PATCH allows 128 integration steps. Constrained PATCH first tries the same lift and allows 512 steps for a bound-triggered restart. CCIL-MS uses up to eight shooting starts with up to 50 LM iterations per start. Direct uses the rollout objective with a terminal constraint. Solver budgets differ. Report cost including rejected attempts.

Each fit shares **one frozen base, one continued BC control and the same proposals** across B and both assisted training radii. Each B and radius has six student conditions. Ordinary PATCH, constrained PATCH, CCIL-MS and Direct each use all their accepted labels. A second constrained PATCH and CCIL-MS pair uses exactly the intersection of their accepted proposal IDs. Failed physical diagnostics never filter the labels. Empty cohorts use continued BC and are marked as fallbacks. The primary table excludes affected fits, displays their number, and the CSV also contains the operational score with fallbacks included.

| Per pushing plan | Pilot | Full |
|---|---:|---:|
| Fit seeds | 3321 | 3321–3325 |
| Base + continuation updates | 1,500 + 750 | 5,000 + 2,500 |
| Batch size | 64 | 128 |
| Natural + assisted starts per fit and radius | 12 + 12 | 96 + 96 |
| Controlled trials per policy | 81 | 1,176 |
| Natural + reset trials per policy | 9 + 3 | 24 + 8 |
| Policies evaluated, including controls | 38 | 190 |

Augmented updates use half clean and half corrective examples. Continued BC gets the same number of updates, all clean. Within a fit the assisted prefixes reuse the same natural commands, direction and relative magnitude at both radii, 50 and 80 mm/s. The four-command pulse is uniform in the velocity disk before component clipping. Natural starts recur across radii. The full controlled grid crosses three phases, seven offsets on each axis and eight stochastic draws. All comparisons within H pair evaluation starts and inference noise.

**Primary outcome.** Use controlled final pose success, position error at most 2 cm and wrapped angle error at most 0.15 rad. Any-frame success is secondary. For the passage score require final pose success, the T center beyond the far wall and no wall contact at any time. The 12 mm slab is centered halfway between the original starting and target x coordinates. Each side gives the expert 4 mm clearance. These virtual walls affect scoring and visualization only. The policy receives no wall information and the simulator has no wall response. A conservative [swept test](../rechunk/recovery/pushing_passage.py) checks the tool and all nine disks over four physics substeps per command, allowing for the deviation of rotating centers from their chords. An uncertifiable grazing path counts as a collision. Include the inherited expert and disturbed prefix, even when a collision is already unavoidable at handoff.

**Interpretation.** Use paired B differences within H for the correction-length effect. At B=16 compare H=16 and H=32 on ordinary pose success only. That comparison also changes the base fit, available clean windows, learner proposals and sampling noise. The cross-plan check requires identical demonstrations, controlled handoffs, fit seeds and software. Both outcomes of the H=32 original motion come from the same trajectories. Count this as one study. Report all maneuvers, radii, seeds and failures. The 95% intervals are descriptive paired Student t intervals across fits conditional on one demonstration. Reserve claims of generalization for independent confirmation.

To preview a single custom plan, use the lower-level CLI. The example below covers one B value only.

```bash
python -m experiments.peano plan pushing --profile pilot --maneuver switch \
  --prediction 32 --horizons 24 --max-parallel 1 --wandb online
```

## Results and tracking

- Filter the W&B project `shift` by `peano-paths-<maneuver>-h<H>-`. The reference run shows the expert. Student runs show learning curves and a contact replay. The report compares the same contact disturbance across policies and logs controlled outcomes and teacher coverage. Local `motion.html` files allow frame-by-frame inspection.
- Under each pushing `report/`, read `summary.csv` and `deltas.csv` for rates and paired percentage-point differences. For passage use `safe_final_success` and inspect `collision` and `crossed`. For ordinary pose use `final_success`. Check `seeds.csv`, `paired.csv`, `trials.csv`, `pulses.csv`, `coverage.csv`, `overlap.csv` and `rejections.csv` for the underlying records. Keep each complete run root, including the reference, base checkpoints, solver journals, training windows, handoffs, policy checkpoints and evaluation traces.
- The [pendulum comparison](peano_pendulum.md) uses five fresh banks 3322–3326 with eight training and two validation demonstrations each. Every bank has 100 new test resets and uses the same five fit seeds. Keep development bank 3321 separate. The primary comparison uses all accepted constrained PATCH and CCIL-MS starts, H=B=64, K=4, and the fraction holding the last 100 states within 8° after a disturbance at step 350. Average seven radii equally within each bank, then compare the five bank differences.
- `--wandb-per-dataset` sends one W&B report per pendulum bank to avoid the rate limits observed during development. Filter by `peano-pendulum-d<bank>-` and inspect `fits/training-h1`, `fits/training-h64`, `fits/evaluation`, the paired late hold metrics, maps and motion. The report uploads after the fits finish. Individual histories remain in the corresponding task directories throughout training.

## Optional local checks

From the checkout with the project environment active, these commands exercise the software fixtures and the separate CPU integration cases, respectively.

```bash
python -m pytest -q tests/test_peano_paths*.py tests/test_pushing_passage.py
python -m pytest -q scientific_checks/test_peano_paths.py \
    scientific_checks/test_pushing_paths.py scientific_checks/test_pushing_passage.py
```
