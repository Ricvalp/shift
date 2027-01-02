# PATCH versus CCIL-MS · Next experiments

Proposed sequence, 1 January 2027 · Pushing update, 2 January 2027 · [Experiment tracker](../EXPERIMENTS.md) · [Reviewed results](../results/final/README.md)

**Primary question.** When we give both methods the same demonstrations, correction attempts and policy training budget, which produces a policy that succeeds more often on its own?

The pendulum tests whether broader correction coverage improves stabilization. Planar pushing tests whether preserving task-relevant motion improves the final pose. The [Peano launcher](peano.md) implements the initial studies, intermediate supervision, constrained pushing, independent confirmation and the K=8 comparison. It regenerates the data and teacher decisions on the cluster. Later extensions are listed separately below. Unchecked items remain to be run or reviewed.

## Execution order

| Priority | Pendulum and theory | Differentiable planar pushing | Decision |
|---|---|---|---|
| 1 · Start together | [Coverage and stabilization](#pendulum) using the original label protocol | [Metric and horizon comparison](#pushing) with exact dynamics | Which effects survive in autonomous policies? |
| 2 · Explain the result | Extend recovery to 128 actions. Add shooting to the [two-link arm](#arm) | Refit [constrained PATCH policies](peano.md#constrained-pushing-policy-refits) with complete training coverage | Which change accounts for the difference? |
| 3 · Confirm | Repeat on fresh demonstrations and resets | Freeze one configuration. Test fresh fits and handoffs, then both learned models | Report paired policy success with uncertainty, including reversals |
| 4 · Extend | [Narrow-passage reaching and PandaPickCube](#transfer) | New pushes with contact changes or clearance constraints | Does the result transfer to another maneuver or task? |
| 5 · Model quality | Structured pendulum dynamics, then the remaining data sweep | Revisit public Push-T after physical validation | Can a learned teacher replace the exact teacher? |

The independent pendulum replication and the pushing pilots are complete. The [full pushing sweeps](peano_paths.md) supply the development evidence for [held-out confirmation](peano_confirmation.md). The arm needs no policy training. Keep geometry, supervision and dynamics fixed for the pushing length study.

## What we already know

| Archived comparison | PATCH | CCIL-MS | Interpretation |
|---|---:|---:|---|
| [Pendulum recovery](../runs/boundary-full/reports/04b7fd6b19c7e82f/coverage.csv), exact, 64 commands, ±3 | 279/400 | 245/400 | Constrained PATCH covers more starts |
| [Pendulum single-action policy](../runs/pendulum-students-full/reports/82eb75c430f942b3/report.md), final hold | 3,345/4,000 | 3,241/4,000 | +2.60 percentage points |
| Pendulum chunk policy, final hold | 3,422/4,000 | 3,353/4,000 | +1.73 points |
| [Planar pushing](../results/final/experiment-1/pushing-shooting/README.md), final success, exact | 63.88% | 64.01% | Nearly tied across five fits |
| Planar pushing, standard world model | 62.98% | 64.46% | Shooting leads |
| Planar pushing, geometry-aware multistep model | 64.01% | 64.42% | Shooting leads slightly |

The pendulum policies use constrained PATCH and all accepted labels. Shooting wins on the 150 starts shared by all four generators. The pushing rows use ordinary PATCH. Each policy study has five fits on a single demonstration dataset. The existing subgroup findings motivate the next studies and remain exploratory.

<a id="pendulum"></a>
## Pendulum · 1A, 1C and 1D

**Primary comparison.** Constrained PATCH versus CCIL-MS at \(B=64\), torque ±3, exact dynamics, using every accepted label. The main policy predicts 64 torques and executes four. Repeat with the single-action policy. Both use the [existing regression architecture and 800 + 400 updates](pendulum_students.md).

### 1. Separate coverage from label quality

- [x] The [development replication](../results/PENDULUM_COVERAGE_REVIEW.md) regenerated the teacher data on Peano. It compared the 243 pairwise-shared starts and all labels including the 36 PATCH-only and two shooting-only starts.
- [x] Compare five fixed subsets of 245 of the 279 PATCH starts against all 245 shooting starts. Keep updates and clean samples paired.
- [x] Retain the four-way comparison, frozen base, continued behavioral cloning (BC), copied targets, duplicate sources, direct optimization and ordinary PATCH. In the single-action study, common initial states can still lead to different intermediate training states.

### 2. Confirm stabilization on independent data

The [replication](../results/PENDULUM_REPLICATION_REVIEW.md) is complete. Constrained PATCH gained 4.57 percentage points over CCIL-MS on late chunk stabilization across the five new datasets. CCIL-MS led on the intersection of accepted starts.

- [x] Use **five fresh datasets**, each with eight training and two validation demonstrations, five initialization seeds per dataset and 100 fresh test resets per dataset. Regenerate 400 proposals per dataset with the original 64-step design. Pair resets and disturbance directions across methods. Keep the original dataset for development.
- [x] At expert step 350, apply radii \(0.5,1,1.5,2,2.5,3,4\) times \(\tau\), the dataset's frozen 95th percentile of scaled validation-to-training nearest-state distances. Give every policy 150 steps. **Success requires all final 100 pre-action states within 8° of upright.** Average equally over all seven radii. Report the full curve, including failures.
- [ ] Keep clean and zero-offset controls. Replicate the original steps 100 and 350 with four radii and the step-500 deadline separately. For a direct phase comparison, give both branches 300 steps from handoff and include the expert. This separates initial phase from remaining time.

The observed late \(2\tau\) chunk result was 63.4% versus 50.6%. It was identified after inspecting the [original evaluations](../runs/pendulum-students-full/eval/). Show the full angle–angular velocity recovery map and mark which regions each method covered during training.

### 3. Test the horizon and torque limits

- [ ] Compare \(B=16,32,48,64,80,96,128\) on the same 400 proposals per dataset. Draw 50 common anchors with \(t+128\le499\), four original radii and two directions. Preserve the historical 64-step comparison separately.
- [ ] Start with demonstration/correction limits of 3/3, then 3/4 and 2.5/3, keeping the torque scale at 3. Compare unchanged commands, CCIL-MS, direct, fixed metric, ordinary and constrained PATCH. Include explicit box-constrained shooting and a matched-time comparison alongside the original eight-start solver.
- [ ] Count verified recoveries per attempted start at each horizon. Check both RK4 and RK45, speed and torque. Report intermediate trajectory error and torque deviation on shared successes, plus runtime including failures. Keep shorter horizons where shooting leads visible. This is a teacher comparison.

<a id="pushing"></a>
## Differentiable planar pushing · 1B

**Primary outcome.** After a disturbance, the flow-matching (FM) policy controls the disk autonomously. At the final frame the T must be within **2 cm and 0.15 rad** of the goal simultaneously. Report success across approach, contact and rotation with equal phase weights. Any-frame success is secondary. Report nominal resets and natural learner handoffs separately.

**Why this test.** In the [saved exact-dynamics rollouts](../runs/pushing-horizons/k4/), 2,119 of PATCH's 2,124 failures missed the angular tolerance. The median deviation of the mean four-command prefix velocity was about 0.014 m/s in training and 0.057 m/s in evaluation. Test geometry and training coverage separately.

### 1. First comparison with exact dynamics

- [x] Keep one demonstration, prediction length \(H=16\), execution interval \(K=4\), and compare correction lengths \(B=8,16\). Use the same 96 natural and 96 assisted proposals per fit across teachers and horizons. Train the FM base for 5,000 updates and continue for 2,500 updates with the original 50/50 batch split.
- [x] Cross both horizons with the four geometries below. Apply every geometry to **both PATCH and direct optimization**. At each horizon include CCIL-MS and fixed action-only transport. Share the frozen base and continued BC. This gives ten corrective training conditions per horizon, plus the shared controls. Keep copied and duplicated examples for the selected comparison.
- [x] Complete the single-seed check and the [five-seed development comparison](../results/PUSHING_DEVELOPMENT_REVIEW.md). Seed 3321 counts once. The CUDA comparison has its own regenerated inputs. Keep the earlier workstation scores separate.

| Geometry | Proposed change to the [current rollout metric](pushing_model.md) |
|---|---|
| Standard | Keep the current state and action scales |
| Pose | Normalize T translation and angle by 0.02 m and 0.15 rad throughout the correction |
| Rotation | Multiply the squared T angle and angular velocity terms by four |
| Replan | Multiply the squared state terms at the first replan, \(t=4\), by four |

Each variant starts from Standard. Change only the rollout objective, with consistent derivatives including the mixed state–action term. Keep policy inputs, action bounds of ±0.25 m/s, full-state endpoint scaling, \(10^{-6}\) feasibility tolerance and physical scoring fixed. The proposed weights are development choices.

### 2. Test the other mechanisms individually

**Completed.** The [intermediate supervision study](../results/PUSHING_INTERMEDIATE_REVIEW.md) found lower final success for every teacher in every paired fit when half the corrective examples moved to the next replan. Keep the initial disturbed state as the training input.

The [constrained pushing study](../results/PUSHING_CONSTRAINED_REVIEW.md), [teacher budget check](../results/PUSHING_CONSTRAINED_RETRY_REVIEW.md) and [policy refits](../results/PUSHING_CONSTRAINED_REFIT_REVIEW.md) are complete. At 80 mm/s only two final successes out of 5,880 separated constrained PATCH and CCIL-MS. The [next plans](peano_paths.md) vary the correction length and the demonstrated motion.

| Order | Intervention | Paired control |
|---|---|---|
| 1 · Complete | Train from the initial disturbed state and the corrected state four actions later | Compared PATCH, CCIL-MS, Direct and Fixed with their own initial-window controls at equal training budgets |
| 2 · Complete | Enforce velocity bounds inside PATCH. Vary assisted pulse radius over 0.025, 0.05, 0.08 m/s | Compared ordinary PATCH, constrained PATCH and CCIL-MS at every radius with identical proposals |
| 2a · Complete | Restore the missing starts at a fixed 512-step limit | Compared with CCIL-MS on identical training starts, original constrained PATCH, ordinary PATCH and continued BC |
| 3 · In progress | Compare B=8,12,16 with H=16 and B=16,24,32 with H=32 at K=4 | Share one base per H. Compare ordinary pose success at B=16 across H |
| 4 · In progress | Test an S-shaped push, a contact switch, two successive rotations and a narrow passage | Train one policy family per demonstration. Score both ordinary success and safe passage on the original H=32 trajectories |

The [second training window](peano_pushing.md#intermediate-supervision) used the teacher-predicted state at \(K\), the remaining \(B-K\) corrective commands and enough expert suffix to fill \(H\). Both controls and treatments required the extra four commands. For learned teachers, use simulator replay only for auditing. For the passage task, report collision-free final success separately from ordinary pose success.

The [frozen replanning study](../results/final/experiment-1/pushing-horizons/README.md) is complete. [Stage 2](pushing_horizons.md) at \(K=B=8\) is implemented. No local result has been verified. It changes the prefix and handoff, so compare policies within that study. It can proceed independently.

### 3. Select once and confirm

The [Peano confirmation launcher](peano_confirmation.md) implements the exact-dynamics comparison. The primary contrast for each of the five outcomes is constrained PATCH minus CCIL-MS, each using its own selected setting. Ordinary PATCH and Direct are also selected independently. At each winning setting compare all four teachers with matched training, coverage controls and clean-target controls. Keep the two original-motion scores together when interpreting the results.

- [ ] Use the existing five seeds and 7×7 grid for development. Rank each method's designs by its own mean validation final success. Record all variants. Freeze one PATCH design, the best validation shooting configuration and the corresponding direct comparison before confirmation. Give both solvers the same opportunities to tune shared settings.
- [ ] The primary comparison uses the selected PATCH and shooting policies under exact dynamics. Also compare shooting and direct at PATCH's horizon, training scheme and proposal distribution. Include ordinary PATCH and equal-update BC. This isolates what the new geometry contributes.
- [ ] Use five new fit seeds and 49 fresh, prespecified two-dimensional offsets per phase within the original velocity range, eight paired draws each. This gives 1,176 controlled trials per fit. Keep confirmation offsets separate from training and validation. Report the original grid separately for continuity.
- [ ] Repeat the locked comparison under exact, standard and geometry-aware multistep dynamics. Give both solvers the same frozen model per fit. Keep the [one demonstration plus 127 exploratory trajectories and 32 validation trajectories](pushing_model.md) for model fitting and selection. Policy validation uses separate handoffs.

<a id="arm"></a>
## Two-link arm · 0

- [ ] Add expert-initialized endpoint shooting and fixed-metric transport to the [archived arm design](arm.md). Retain direct, straight PATCH and mean-waypoint PATCH. Use both elbow angles, centered and biased perturbations, 18 scales and fresh projections for all 256 ordered pairs.
- [ ] Test the predicted quadratic excess rollout deformation for isotropic shooting against the observed fourth- and sixth-order PATCH rates. Derive the leading term independently, match endpoint accuracy and check precision under refinement. This supports a claim about label consistency only.

<a id="transfer"></a>
## Transfer and model quality

- [ ] **Planar reaching, 1.** Add a narrow gate around the [forbidden disk](planar.md). Fix widths from expert clearance before comparing solvers. Include the open control, both routes, lateral velocity disturbances and \(K=4,B=8,16\). Compare unchanged commands, shooting, trajectory-ranked shooting at matched cost, direct, fixed and PATCH. Check continuous clearance and rejoining first. Then train FM policies with observable routes and measure collision-free goal attainment.
- [ ] **PandaPickCube, 3.** Validate differentiable replay and derivatives against [native MuJoCo](panda.md). Use one reference and privileged teacher dynamics. Perturb approach, closure and lift. Compare frozen FM, continued BC, CCIL-MS, direct and PATCH. Require the cube center within 3 cm of the target throughout the last 0.2 s. Report drops and grasp failures.
- [ ] **Learned pendulum, 1A and 5.** Fit a structured acceleration model with periodic angle features and affine torque from the same transitions. Disclose the physical prior. Compare with the existing models on held-out rollouts, derivatives and physical recovery before fitting students. Keep the [remaining data sweep](../EXPERIMENTS.md#1a-pendulum-recovery) as a separate follow-up.
- [ ] **Public Push-T, 2.** Keep the public benchmark separate from 1B. Reassess the geometry-aware model, contact sensitivities and controller lag against the local Pymunk replay before expanding to student training. The [competitive benchmarks](../EXPERIMENTS.md#4-competitive-benchmarks) remain on the broader roadmap.

## Reporting decisions

Use CCIL-MS to mean our bounded multistep shooting implementation. Keep the published one-step CCIL comparison separate. Pair the base checkpoint, training budget, proposals, evaluation starts and sampling noise wherever applicable. Report all accepted labels at equal attempts first, then pairwise-shared and equal-count controls. Flag empty pools, solver failures, timing and fallback policies.

Report absolute success rates and paired percentage-point differences with 95% intervals. For pendulum, resample independent datasets first. Within a dataset resample fit seeds and whole reset episodes independently, preserving paired methods and disturbance branches. For pushing, base uncertainty on paired fit differences and show each one. The repeated noise draws share a policy and all fits share one reference.

If only coverage improves, claim broader recovery coverage. If only trajectory errors improve, report that geometric result. A policy advantage requires a reproducible gain in the locked autonomous outcome. Keep inconclusive and adverse results in the comparison.

Log configurations, IDs, solver costs, learning curves, success rates and paired task-space videos to W&B. Preserve verified checkpoints, data, rejected attempts, trajectories and reports in the [final archive](../results/final/README.md). Prepare a pendulum recovery map, a pushing final-success table and an arm scaling figure for review.
