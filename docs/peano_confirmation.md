# Peano · Planar pushing confirmation with exact dynamics

[Experiment plan](experiment_plan.md#pushing) · [Development runs](peano_paths.md) · [Cluster setup](peano.md)

**Question.** On fresh fits and controlled disturbances, does a policy trained with constrained PATCH achieve higher final success than one trained with CCIL-MS? Each teacher gets the same menu of development settings. Both use exact dynamics. This study tests new fits and handoffs on the existing demonstrations. It does not measure transfer to other demonstrations, a learned model or public Push-T.

## 1. Finish development on Peano

Keep the checkout unchanged until **all** arrays and reports have finished. Each worker checks a source fingerprint when it starts. In the existing checkout run

```bash
cd ~/shift
module load slurm/slurm/25.05
source .venv/bin/activate
export WANDB_PROJECT=shift
squeue -u "$USER"

bash hpc/peano/paths.sh verify lengths
bash hpc/peano/paths.sh verify maneuvers
```

If either verification fails, inspect the affected run and resume it on the same checkout using the [development guide](peano_paths.md). Review both groups before updating the checkout. In particular, check for empty label pools, incorrect reference or passage geometry and missing seeds. Compare any-frame and final success on the S-curve. If the policy still fails to stop, keep a separate experiment for late clean windows with a masked loss. Changing the sampler here would change the comparison.

## 2. Inspect and freeze the settings

After both groups verify, update the idle Peano checkout. The preview reads saved development reports. It does not fit policies, write a lock or use Slurm.

```bash
git pull --ff-only
bash hpc/peano/paths.sh preview confirmation
```

The selector requires the five full runs from the development guide in `runs/peano/`. It verifies plan and receipt chains, hashes every file used for selection and checks the controlled starts, demonstration and fit seeds. The earlier `verify` commands additionally rehash all artifacts. Preview prints the twenty choices and any BC fallback counts.

| Outcome | Development sources | Candidate settings per teacher | Ranking and confirmation metric |
|---|---|---:|---|
| Original push | Original H=16 and passage H=32 | 12 | Final pose |
| S-curve | S-curve H=32 | 6 | Final pose |
| Contact switch | Switch H=32 | 6 | Final pose |
| Double rotation | Double rotation H=32 | 6 | Final pose |
| Safe passage | Passage H=32 | 6 | Collision-free crossing and final pose |

At H=16 the correction lengths B are 8, 12 and 16. At H=32 they are 16, 24 and 32. Each length has assisted velocity radii of 50 and 80 mm/s. All use standard geometry, one initial corrected window, four commands per replan and the [development solver budgets](peano_paths.md#pushing-design). Earlier geometry and intermediate-supervision studies are separate. No thresholds, model selection or solver settings are tuned on confirmation outcomes.

For each outcome, independently select constrained PATCH, ordinary PATCH, CCIL-MS and Direct using all accepted labels. Maximize the mean controlled success on development seeds 3321–3325. Every fit has 1,176 trials, so ranking uses integer successes out of 5,880. Ties favor shorter H, then shorter B, then the smaller assisted radius. If augmentation failed, count the observed continued BC fallback in the development ranking and record it. Do not remove difficult seeds.

```bash
bash hpc/peano/paths.sh lock confirmation
bash hpc/peano/paths.sh plan confirmation
```

The lock file `plans/paths-confirmation.json` contains all 144 development scores with per-fit counts, provenance, decisions and the confirmation protocol. The lock command refuses to overwrite an existing file. Plan and submit both reconstruct the selection and require an exact match. There are no manual overrides for settings or seeds. An existing valid lock can be used directly for planning and submission. A source change or an incomplete study calls for inspection before proceeding.

## 3. Submit the five outcomes together

After reviewing the lock and plan, submit once. These commands assume the environment from step 1.

```bash
bash hpc/peano/paths.sh submit confirmation
bash hpc/peano/paths.sh status confirmation

# After all stages complete
bash hpc/peano/paths.sh verify confirmation
```

One plan under `runs/peano/paths-confirmation` shares each base, both assisted banks, frozen-policy evaluation and continued BC within motion, H and fit seed. It trains each distinct winning setting once, even if several teachers or both original-motion outcomes select it. Reference, base, teacher, student, outcome and overall report stages use Slurm dependencies. The cap is eight concurrent allocations per array with up to 16 CPU tasks or four clients per H200. After an interruption inspect the logs and wait for the plan to leave the queue, then use `python -m experiments.peano resume runs/peano/paths-confirmation` on the same checkout.

### What changes in confirmation

- Use new seeds 4321–4325. The FM base gets 5,000 updates. Each continuation gets 2,500 updates with batch size 128. Continued BC uses all clean examples. Augmented policies use equal clean and added counts. Each teacher gets 96 natural and 96 assisted attempts per fit and setting. Their computational costs can differ.
- At each selected setting train eleven continuations. Four use all accepted labels. Two use the constrained PATCH and CCIL-MS intersection of accepted proposal IDs. Three use equal counts across both PATCH variants and CCIL-MS, with fixed random priorities per fit and ID. Two keep the constrained PATCH IDs and use unmodified demonstrated commands from either the clean expert input or the disturbed query. These controls distinguish the effect of corrected targets from resampling or state augmentation.
- Each trained policy is evaluated on two grids. The primary axes in mm/s are x = (−75, −45, −15, 0, 15, 45, 75) and y = (−75, −50, −15, 5, 15, 45, 75). The secondary grid uses the original (−80, −40, −20, 0, 20, 40, 80) on both axes. Both grids have 49 offsets × 3 phases × 8 draws = 1,176 controlled trials per fit. Keep them separate. The zero-offset control is outside the fresh grid. Natural handoffs and resets also have separate scores.
- The reports check applied prefixes and handoff identities and re-score the saved traces. A final hit requires the T center within 2 cm and orientation within 0.15 rad simultaneously. Safe passage additionally requires crossing the far wall and avoiding contact throughout, including before handoff. The virtual gate definition and demonstration are checked against development before training. Pose-only results ignore the walls.
- Pair draws within each H and grid. The independently selected methods can differ in H, changing their bases, clean windows, policy proposals and sampling noise. Cross-H comparisons align controlled starts and fit seeds. Use same-setting comparisons to isolate teachers. Natural handoffs depend on the base, so omit cross-H comparisons for them.

## 4. Read the results

Start with `report/report.md` and `report/primary.csv`. The primary contrast is the independently tuned constrained PATCH policy minus the independently tuned CCIL-MS policy in percentage points. The report retains all five outcomes including losses. It gives paired Student t intervals across five fits and Bonferroni intervals across the five outcomes. Both rely on the t approximation with four degrees of freedom. The original and safe passage scores share a demonstration and may share fitted policies. Trials and noise draws are not independent fits. An empty label pool makes any affected treatment estimate unavailable. The operational columns retain all five fits including fallbacks.

- `report/development.csv` and `report/lock.json` record the original selection.
- `outcomes/<outcome>/report.md` links the matched comparisons, BC controls, original-grid results, individual fits, trial events, teacher coverage and cost, rejections and the fixed contact replay. Filter `summary.csv` and `deltas.csv` by grid and split. Never pool repeated policies or grids.
- In W&B project `shift`, filter by the group prefix `peano-paths-confirm-`. Look at the overview, then the five outcome runs. Each matches the first fit's positive-y contact disturbance with zero x and the first draw. Student runs retain their own learning curves and both sets of evaluation metrics.
- Keep the entire run root, including the plan, receipts, reference, teacher journals, training windows, checkpoints, handoffs, evaluation archives and motion galleries.

The subsequent learned-dynamics study needs separate maneuver-specific exploratory data and validation. The existing original-motion WM generator assumes a 96-step demonstration and cannot be reused unchanged on the 144-step motions.
