# SHIFT experiment tracker

**Updated 2 January 2027** · [Original plan](prompt.md) · [Pendulum addendum](SHIFT-pendulum-addendum.md) · [Manuscript](paper/experiments.tex) · [Reviewed archive](results/final/README.md)

**Next experiments** · Verify the [five full pushing development runs](docs/peano_paths.md), then [freeze settings and confirm on fresh fits and offsets](docs/peano_confirmation.md). The [combined plan](docs/experiment_plan.md) separates development from confirmation.

**Latest reviews** · [Pendulum model and solver diagnostics](results/final/experiment-1/pendulum-ab/README.md), [five-seed planar pushing comparison](results/final/experiment-1/pushing-shooting/README.md) and [intermediate supervision](results/PUSHING_INTERMEDIATE_REVIEW.md) are complete. The [pendulum data sweep](#1a-pendulum-recovery) remains open. **Public Push-T remains on hold** after the two physical checks in [Experiment 2](#2-public-push-t).

## Progress at a glance

| Study | Status | What remains |
|---|---|---|
| [0. Two-link arm](#0-two-link-arm) | **Complete, archived** | Optional waypoint and scalar sweeps |
| [1. Planar reaching](#1-planar-reaching) | **Complete, archived** | Optional tighter numerical check |
| [1A. Pendulum recovery](#1a-pendulum-recovery) | **Pilot complete, full 2/61** | 59 world-model conditions in the original sweep |
| [1A. Learned-model diagnostics](#1a-learned-model-diagnostics) | **Full A and B1–B3 complete, archived** | One fit seed and eight training demonstrations |
| [1A addendum. Torque limits](#1a-addendum-torque-limits) | **Three primary settings complete** | Four control settings, solver checks, full scaling and model mismatch |
| [1B. Differentiable planar pushing](#1b-differentiable-planar-pushing) | **Five fits, frozen replanning, metric comparison, intermediate supervision, constrained pushing and 512-step refits complete** | [Longer horizons and new motions](docs/peano_paths.md). Separate [Stage 2](docs/pushing_horizons.md) with eight-command prefixes and retraining |
| [1C.0. Pendulum BC diagnosis](#1c0-pendulum-bc-diagnosis) | **Complete** | Diagnostic reference for student training |
| [1C and 1D. Pendulum policies](#1c-and-1d-pendulum-policies) | **Pilot, full, coverage and [independent replication](results/PENDULUM_REPLICATION_REVIEW.md) complete** | Optional shorter corrections and faster replanning |
| [2. Public Push-T](#2-public-push-t) | **Pilot A and longer-model repeat complete** | Pilot B and full student study on hold |
| [3. PandaPickCube](#3-pandapickcube) | **Demonstration baseline only** | Differentiable physics, corrections and paired policy study |
| [4. Competitive benchmarks](#4-competitive-benchmarks) | **Planned** | Matched-budget Push-T, Meta-World, selected Diffusion Policy comparisons |
| [5. World models and corrective labels](#5-world-models-and-corrective-labels) | **Partial** | Larger physical comparison, ablations and consistency versus recovery |
| [Website demonstrations](#website-demonstrations) | **Two notebooks checked** | Differentiable Panda augmentation is a placeholder |

Experiments 0–5 follow the [original numbering](prompt.md). The pendulum studies and compliant pushing (1A–1D) were added later. The letters A–F within the torque addendum refer only to that study.

**How to maintain this file.** Check a box after verifying the named run and its methods. Record the seed, data or reference IDs, and a report link. Keep a pilot separate from a full run. Unchecked items are unfinished. *Optional* and *proposed* items are separate from the main plan. Links into `runs/` and `results/` refer to the workstation. The [archive index](results/final/README.md) lists the reviewed copies.

### Method names and metrics

- **PATCH** is the manuscript name for ReCHUNK, also called `lift` or horizontal transport in the code. It uses a metric on the predicted trajectory and actions. **Fixed** uses action-only transport. **Direct** optimizes the whole rollout subject to the endpoint constraint. **Direct action** changes that optimization objective to action distance alone.
- **Unchanged** means applying the original expert commands from the perturbed state. **Frozen base** is the initial policy. **Continued BC** gives behavioral cloning the same extra updates using demonstrations alone. **Duplicate** repeats the clean examples at selected source times. **Copied** pairs perturbed inputs with the original expert targets.
- **WM** means world model. **FM** means flow matching. **H** is the predicted chunk length, **K** the number of commands executed before replanning and **B** the correction length. **EERD** measures expected excess rollout deformation relative to fresh optimization.
- Keep four outcomes separate. A teacher can accept a label in its model, pass physical replay, improve a frozen controller's performance, or improve a newly trained policy. Each needs its own evidence.
- **CCIL** appears in several roles. The pendulum continuity-regularized WM, our CCIL-inspired shooting solver, a one-step predecessor generator, the published CCIL baseline and our multistep variant are separate comparisons.

## 0. Two-link arm

**Question.** Does the predicted geometry explain the scaling and consistency of corrective labels?

- [x] **Main grid.** Direct rollout projection, straight PATCH and PATCH via the true mean prefix. Compare centered and biased perturbations at 90° and 0° elbow angles. Use 18 scales, 256 ordered pairs per setting, independent coefficient predictions and fresh pairwise projections.
- [x] **Numerical repeat.** The [first run](runs/arm/failures.txt) had 17 incomplete settings. The complete [arm-v2 replacement](results/final/experiment-0/arm/README.md) resolved 216/216 settings and passed 24 refinements. Use only the replacement for reporting. Slopes were approximately four and six, respectively.
- [ ] **Optional waypoint sweep.** Biased bent arm, two-leg PATCH through λ times the mean, λ from −1 to 3 in steps of 0.5. Compare against the independent theoretical curve, including straight and mean paths.
- [ ] **Optional scalar supplement.** Direct, straight and mean-waypoint assignments with centered and biased queries, nonlinear and affine dynamics, all 16 ordered pairs. The scalar regression test passed. A standalone sweep and report are still outstanding.

[Protocol](docs/arm.md) · [Slopes](results/final/experiment-0/arm/report/slopes.csv) · [Coefficients](results/final/experiment-0/arm/report/limits.csv) · [Figure](paper/figures/arm-scaling.pdf)

## 1. Planar reaching

- [x] **Exact dynamics with nonlinear drag and an obstacle.** Compare unchanged expert actions, direct, fixed and PATCH across upper and lower routes, approach and turn, signed pulses, zero offsets and opposite arrival velocities at the same position. H=16, K=4, B=8. Check the continuation, clearance between samples, endpoint, suffix, effort and route.
- [x] **Affine check.** Disable nonlinear drag and compare direct with PATCH away from bounds.
- [ ] **Optional numerical sensitivity.** Repeat the same reaching design with tighter solver settings.

All three correction methods passed 56/56 trials. Unchanged commands passed the four zero offsets and caused eight collisions. This study measures recovery without student training.

[Protocol](docs/planar.md) · [Archived results and traces](results/final/experiment-1/planar/README.md)

## 1A. Pendulum recovery

**Question.** Can a corrective sequence rejoin a moving expert trajectory, and how sensitive is this to learned dynamics?

- [x] **Pilot.** Exact dynamics plus three WMs trained on eight clean or eight noisy (σ=0.3) blocks. All [seven pilot conditions](runs/pendulum-pilot/progress.json) completed at B=1, 8, 32, 64.
- [x] **Full exact and clean eight-demo comparison.** Eight training demonstrations, two validation demonstrations, 50 anchors × four radii × two directions = 400 starts. Test B=1, 2, 4, 8, 16, 32, 64 at 20 ms per command. Use the recorded expert endpoint, torque ±3, a speed limit, RK4 replay and independent RK45 replay.
- [x] **Separate diagnostics.** One-step reachability bound, one-step CCIL-style disturbed-action predecessor construction, WM rollout and derivative errors, all shooting restarts and four bootstrap check models for the clean eight-demo CCIL-style WM. Evaluate the selected correction followed by frozen BC against BC alone.

**Methods in every full condition.** Report starts recovered at any horizon, with the first model-valid restart at each horizon. The predecessor diagnostic changes the starting state and has a separate denominator.

| Method | Exact, out of 400 | CCIL-style WM, out of 400 |
|---|---:|---:|
| Unchanged expert commands | 0 | 0 |
| Bounded Levenberg–Marquardt shooting, eight restarts | 259 | 20 |
| Bounded direct rollout projection | 252 | 0 |
| Fixed action metric transport | 193 | 1 |
| PATCH | 187 | 1 |

**Remaining full WM sweep.** Each learned column covers five training budgets of 8, 20, 50, 80 and 500 demonstration-equivalent blocks. Every entry below gives completed budgets out of five. The exact model is the 61st condition. Keep the clean BC, validation episodes and recovery starts fixed.

| Collection | CCIL-style continuity penalty | Standard one-step residual MLP | Multistep residual MLP |
|---|---|---|---|
| Clean controller | 1/5, eight only | 0/5 | 0/5 |
| Controller with σ=0.1 action noise | 0/5 | 0/5 | 0/5 |
| Controller with σ=0.3 action noise | 0/5 | 0/5 | 0/5 |
| Random action segments | 0/5 | 0/5 | 0/5 |

- [ ] **59 remaining full conditions.** These are individually enumerated in [progress.json](runs/pendulum-full/progress.json). Noisy and random data use extra simulator interaction.
- [ ] **Optional controls.** Historical reset values, epoch-matched versus update-matched WM fitting, independent fit seeds and separately varied data pools.

[Study protocol](docs/recovery.md) · [Controller, split and models](docs/pendulum_model.md) · [Coverage](runs/pendulum-full/coverage.csv) · [Validation](runs/pendulum-full/validation.csv) · [Pendulum results](docs/pendulum-results.md)

## 1A. Learned-model diagnostics

The [learned-model extension](runs/pendulum-learned/report.md) uses the eight clean demonstrations and seed 3321. Its standard and multistep fits are separate from the original 61-condition sweep. The [A/B protocol and commands](docs/pendulum_ab.md) use the same 400 perturbations and the 279 physically verified constrained PATCH labels at B=64 from the torque study.

- [x] **Frozen controls.** Verified receipts for CCIL-style, standard one-step and multistep ReLU models. Each tests unchanged commands, eight-restart shooting, direct projection, fixed metric, PATCH and torque-constrained PATCH.
- [x] **[A/B end-to-end check](runs/pendulum-ab-check/report.md).** All 15 cells completed at seed 3321. The eight perturbations share one anchor (episode 82, step 35). All 1,008 recorded-target control decisions matched the archive and all 158 accepted decisions had physical audits. All seven verified recoveries came from the same perturbation. Use the full study for comparisons.
- [x] **A. Model error.** All three original models saw the same expert, perturbed and exact-corrected trajectories. They recognized only 5–7 of the 279 physically valid corrections against the recorded target. [Model diagnostics](runs/pendulum-ab/diagnostics.csv)
- [x] **B1. Target.** All six methods tested with the recorded and replay targets. All 50,400 recorded-target decisions matched the prior study. Constrained PATCH recovered 0/400 at B=64 for all three ReLU models under either target.
- [x] **B2. Activations.** Repeated A and B1 with SiLU, Softplus and tanh, holding data, seed and 800 updates fixed. With the recorded target, Softplus constrained PATCH verified 73/400 at B=16 and 3/400 at B=64. Shooting verified 87/400 and 10/400 respectively.
- [x] **B3. Endpoint tolerance.** On the three ReLU models and both targets, the endpoint-ball solver verified at most 2/400 at B=64 with the physical criterion unchanged.

[Full A/B review and archive](results/final/experiment-1/pendulum-ab/README.md) · [All 15 stages](runs/pendulum-ab/report.md) · [Paired outcomes](runs/pendulum-ab/paired.csv)

## 1A addendum. Torque limits

**D** is the demonstration torque cap, **C** the correction cap, **S** the metric's action scale and **P** the frozen BC deployment cap. All caps are symmetric. P=3 unless explicitly varied. The policy never exceeds C. Changing D regenerates expert trajectories from the same resets and changes the fitted BC.

### A–D. Reproduction, reachability, limits and methods

- [x] **Historical ±4 repeat.** Ordinary PATCH, same 400 starts and BC, only C changed from 3 to 4. Any-horizon recovery rose from 187 to 285, with 98 gains and no losses. [Horizon results](runs/pendulum-torque4/summary.csv)
- [x] **Pilot and reproduction.** The [boundary pilot](runs/boundary-pilot/reports/3a6f0d54a2bc982f/report.md) used four starts and five horizons. The full study reproduced [8,400 matched historical attempts](runs/boundary-full/reports/04b7fd6b19c7e82f/reproduction.csv).
- [x] **First-direction tests.** All five S=3 settings below. Compare fixed and rollout metrics, torque-weight penalties λ=0, 9, 99, 999 at D=C=S=3, feasible tangent directions, inward reserve, rank and conditioning.
- [x] **Independent reachability on the three primary settings.** Fixed-winding equality, wrapped endpoint tolerance, and full replay with speed and integration checks. Keep numerical exclusions, witnesses and unresolved cases distinct. The independent solver supplies no student labels.
- [x] **Primary teacher and utility comparison.** Same 400 starts per setting, seven horizons. Execute each correction, then the frozen BC. Measure endpoint recovery, upright time, final hold and first-valid-horizon benefit. A useful recovery passes physical replay and increases upright time.

**Teacher groups**

- **Original five** — unchanged, bounded shooting, direct rollout, fixed transport and ordinary PATCH.
- **Boundary variants** — constrained PATCH, shared interior reference followed by smooth PATCH, and shared reference with constrained fallback. Also compare direct projection from the shared reference on a focused 32-start subset.

| D / C / S | Comparison | Finished | Remaining |
|---|---|---|---|
| 3 / 3 / 3 | Original limits | Original five, boundary variants, oracle and utility | Solver diagnostics below |
| 3 / 4 / 3 | Capacity alone | Same primary suite | Optional P=4 sensitivity |
| 2.5 / 3 / 3 | Reserve during collection | Same primary suite with its own BC | Solver diagnostics below |
| 2.5 / 2.5 / 3 | Remove guaranteed reserve | First directions | Oracle and original five |
| 2.5 / 4 / 3 | Complete collection by capacity comparison | First directions | Oracle and original five |
| 3 / 3 / 4 | Metric scale alone | Pending | Ordinary PATCH and direct |
| 3 / 4 / 4 | Capacity and metric together | Pending | Ordinary PATCH and direct |

Constrained PATCH recovered **279, 357 and 312** of 400 starts in the first three rows, with **263, 309 and 270** useful recoveries. These counts use any horizon. At B=64 under original limits, ordinary PATCH recovered 180 and constrained PATCH recovered 279.

- [ ] **Solver diagnostics.** Bracket the minimum feasible torque for both D values, halve the constrained continuation step in all three primary settings, and independently audit failed intermediate and endpoint solves.
- [ ] **Optional extensions.** Boundary variants on the two remaining D=2.5 settings, P=4 at D/C/S=3/4/3, and independent demonstration pools with data seeds 3322–3325. These vary the data separately from the training seeds in 1C/1D.

[Runbook](docs/pendulum_boundary.md) · [Oracle](docs/pendulum_oracle.md) · [Solvers](docs/pendulum_methods.md) · [Full inventory](runs/boundary-full/reports/04b7fd6b19c7e82f/inventory.csv) · [Full results](runs/boundary-full/reports/04b7fd6b19c7e82f/report.md)

### E. Local consistency at torque limits

- [x] **Precision pilot only.** [36 of 50 attempted settings complete](runs/boundary-pilot/reports/3a6f0d54a2bc982f/scaling.md), five of those flagged for precision. The physical pilot covered one centered window. The following boxes track the full study. Inspect missing and flagged cases before interpreting slopes.
- [ ] **E1, analytic fixture.** Compare shared shifts with minimum and larger reserve, unshifted transport, biased and positive shifts, two-atom paired zero-excess and one-sided assignments, and three-atom alternatives. Check against independent high-precision projections and refined quadrature.
- [ ] **E2, finite distributions.** Compare the finite-bank quadratic program with the two-atom construction, three-atom witness and cleared transport. Include the small physical eight-direction program where eligible.
- [ ] **E3, physical pendulum.** On preselected saturated and interior windows compare shared smooth PATCH, constrained PATCH, bounded direct and ordinary PATCH. Check unavailable windows, independent derivative predictions, EERD and deformation over eight scales with angular and precision refinement.
- [ ] **Optional shifted distribution.** Compare straight and mean-waypoint paths from the same repaired reference.

[Precision protocol and selection](docs/pendulum_scaling.md)

### F. Model mismatch

- [ ] **Analytic mismatch.** Keep true gravity fixed. Vary teacher gravity by 0, ±2% and ±5% for D=3 and 2.5 at C=S=3. Compare ordinary, shared and constrained PATCH with direct on 32 starts at B=8, 32, 64. Use both the recorded target and the model's expert replay target. Check residual decomposition, physical recovery and frozen-BC utility.
- [x] **[Learned dynamics comparison](runs/pendulum-learned/report.md).** Compared constrained PATCH against shooting, ordinary PATCH, direct, fixed metric and unchanged commands on the original 400 starts with three frozen WMs. The [A/B review](results/final/experiment-1/pendulum-ab/README.md) verifies the recorded-target results and compares both targets.

## 1B. Differentiable planar pushing

**Question.** Does training on corrections around one demonstration help an FM policy push a rigid T? This is the compliant simulator with a velocity-controlled disk. Public Push-T uses a different plant, commands and data.

- [x] **Pilot, seed 3321.** Three dynamics conditions, same nine policy rows as below, 12 natural and 12 assisted proposals, 1,500 base and 750 post-training updates. [Pilot review](results/PUSHING_PILOT_REVIEW.md)
- [x] **Full, seed 3321.** H=16, K=4, B=8. One policy demonstration. Both learned WMs use that demonstration plus 127 exploratory trajectories, 32 validation trajectories and 10,000 updates. Compare exact dynamics, standard one-step WM and geometry-aware multistep WM.
- [x] **Teacher study.** Compare fixed, direct and PATCH against unchanged commands on the same 96 natural and 96 assisted proposals per condition. Measure model acceptance, physical gains at steps 4 and 8, pose and full-state error, prediction and Jacobian error. Exact PATCH accepted 184/192. Of these, 108 helped at step 4 and all 184 helped at step 8.
- [x] **Student study.** Train one FM base for 5,000 updates. Continue for 2,500 updates per training condition. Pool natural and assisted labels for fitting. Evaluate from reset, from a fresh learner prefix, and from controlled offsets at approach, contact and rotation.

**Original full controlled results, seed 3321.** [Full report](results/PUSHING_FULL_REVIEW.md) · [Manifest](runs/pushing-full/manifest.json) · [Scores](runs/pushing-full/policy.csv)

Each entry is the number of successes **at any frame / at the final frame** out of 1,176 trials (three phases × 49 offsets × eight paired noise draws). Both 2 cm and 0.15 rad tolerances must hold together. Repeated control columns reuse the same outcomes.

| Student supervision | Exact | One-step WM | Geometry-aware multistep WM |
|---|---:|---:|---:|
| Frozen FM base | 696 / 619 | 696 / 619 | 696 / 619 |
| Continued BC | 716 / 632 | 716 / 632 | 716 / 632 |
| Duplicate PATCH sources | 713 / 634 | 706 / 617 | 706 / 621 |
| Copied expert commands at PATCH inputs | 706 / 632 | 699 / 618 | 699 / 621 |
| Fixed action metric | 779 / 720 | 794 / 717 | 791 / 737 |
| Direct | 775 / 718 | 804 / 716 | 788 / 725 |
| PATCH | 792 / 709 | 797 / 732 | 779 / 714 |
| Direct on shared proposals | 784 / 717 | 795 / 716 | 773 / 711 |
| PATCH on shared proposals | 781 / 717 | 787 / 716 | 793 / 737 |

The shared training sets contain 168, 161 and 159 proposals, respectively. PATCH improved over continued BC in all three conditions. Direct and PATCH tied on final success with the exact shared set. The better eight-step object predictions of the multistep WM did not yield higher PATCH final success in this fit.

### Shooting comparison and replication

- [x] **Shooting pilot, seed 3321.** Verified all three conditions and all 12 policies. Shared counts were 23 exact, six one-step and 24 multistep. With exact dynamics, PATCH had smaller step-4 full-state error on 19/23 shared proposals. Both matched policies finished successfully on the same 43/81 controlled trials. [Pilot review](results/PUSHING_SHOOTING_PILOT_REVIEW.md) · [Commands and protocol](docs/recovery.md#1b-shooting-comparison)
- [x] **Full comparison, seed 3321.** Verified all three conditions and all 12 policies. Shared counts were 181 exact, 173 one-step and 175 multistep. With exact dynamics, PATCH had smaller step-4 full-state error on 151/181 shared starts. Matched PATCH and shooting achieved 709 and 708 final successes out of 1,176 controlled trials. [Full review](results/PUSHING_SHOOTING_3321_REVIEW.md) · [Paired results](runs/pushing-shooting-3321/policy-comparison.csv)

The expanded study keeps all nine rows above and adds **Shooting**, **Matched PATCH** and **Matched shooting**. The solver is a CCIL-inspired adaptation. It uses up to eight initializations with at most 50 bounded Levenberg–Marquardt steps each. The figures in the table above predate this comparison.

All five fits used the **entire full design** above, including three dynamics conditions, controls and common-proposal comparisons. The data seed 3321, reference, goal, training budgets and evaluation grid stayed fixed. The run seed affects training, proposal draws and sampling noise. Within each seed the methods shared the same base, proposals and evaluation noise.

- [x] [3322](runs/pushing-shooting-3322/policy.csv)
- [x] [3323](runs/pushing-shooting-3323/policy.csv)
- [x] [3324](runs/pushing-shooting-3324/policy.csv)
- [x] [3325](runs/pushing-shooting-3325/policy.csv)
- [x] **[Five-seed review and archive](results/final/experiment-1/pushing-shooting/README.md).** PATCH and shooting beat continued BC in all 15 controlled comparisons. Mean final-frame differences for PATCH versus shooting were −0.14, −1.48 and −0.41 percentage points for exact, standard and multistep dynamics. On shared proposals these became −0.26, +0.09 and −0.12. [Paired differences against BC, direct and shooting](results/pushing-shooting-five-seeds/summary.csv)
- [ ] **Optional follow-ups.** Vary demonstration and goal separately and isolate geometric features from the multistep loss.

### Execution interval and correction length

The [two-stage protocol](docs/pushing_horizons.md) keeps H=16 and B=8. Both stages cover seeds 3321–3325 and all three teacher dynamics. Each reports any-frame and final-frame task success, full-state tracking and T pose errors. [Stage 1 progress](runs/pushing-horizons/progress.json)

- [x] **Stage 1, archived K=4.** Re-scored the original [frozen policies](runs/pushing-horizons/k4/report/report.md) against the original handoffs. All selected trial scores matched the saved evaluations.
- [x] **[Stage 1, K=8](runs/pushing-horizons/comparison-k8.md).** Replanning every eight commands reduced PATCH's step-eight state error but lowered its mean final success by 1.21, 0.92 and 0.83 percentage points relative to K=4 for exact, standard and multistep dynamics respectively. All 144,960 trial records verified.
- [x] **[Stage 1, K=2](results/final/experiment-1/pushing-horizons/README.md).** All 144,960 trial records verified. PATCH gained 0.10, 0.14 and 0.29 percentage points in final success over K=4 with exact, standard and multistep dynamics. Against shooting at K=2 the differences were +0.68, −0.39 and −0.26 points. [All three intervals](runs/pushing-horizons/comparison.md)
- [ ] **Stage 2, K=B=8.** Implemented separately. Generate eight-command prefixes, regenerate the corrective training sets, retrain and evaluate all 12 policies. Handoffs change, so the clean comparison of replanning intervals comes from Stage 1.

[Study protocol](docs/recovery.md) · [Simulator and WMs](docs/pushing_model.md) · [Teacher results](runs/pushing-full/summary.csv) · [Motion gallery](runs/pushing-full/motion.html) · [Corrections figure](paper/figures/pushing-corrections.pdf)

### Peano · Planar pushing at K=4

- [x] **[Metric and length development study](results/PUSHING_DEVELOPMENT_REVIEW.md).** Five paired fits, one demonstration, exact dynamics. Both B=8 and B=16 with standard, pose, rotation and replanning metrics for PATCH and Direct. Compare with CCIL-MS, Fixed, the frozen base and continued BC.
- [x] **[Intermediate supervision](results/PUSHING_INTERMEDIATE_REVIEW.md).** At H=B=16 and K=4, moving half the corrective examples to the next replan reduced final success in every fit for PATCH, CCIL-MS, Direct and Fixed. Controls included pairwise shared starts for PATCH against CCIL-MS and Direct, copied commands, duplicate clean sources, frozen base and continued BC. [Protocol](docs/peano_pushing.md#intermediate-supervision)
- [x] **[Constrained pushing](results/PUSHING_CONSTRAINED_REVIEW.md).** Compared ordinary PATCH, constrained PATCH and CCIL-MS using identical training proposals across methods at 25, 50 and 80 mm/s. Standard geometry, exact dynamics, H=B=16, K=4. The original autonomous scores use a bounded step limit of 128. [Protocol](docs/peano_pushing.md#constrained-pushing)
- [x] **[Integration budget](results/PUSHING_CONSTRAINED_RETRY_REVIEW.md).** Raising the limit to 512 recovered all 47 missing labels. Both constrained PATCH and CCIL-MS now cover every proposed start. The four-step teacher comparison and solver costs are recorded separately from policy success.
- [x] **[Constrained PATCH policy refits](results/PUSHING_CONSTRAINED_REFIT_REVIEW.md).** Eleven affected students refitted. At 80 mm/s final success was 98.27% for constrained PATCH and 98.23% for CCIL-MS. The intervals include zero at all three radii.
- [ ] **[Horizon comparison](docs/peano_paths.md).** At K=4 compare B=8,12,16 for H=16 and B=16,24,32 for H=32. Test PATCH, constrained PATCH, CCIL-MS, Direct, the shared constrained PATCH and CCIL-MS pair, continued BC and the frozen base with assisted radii 50 and 80 mm/s.
- [ ] **[New pushing motions](docs/peano_paths.md).** Repeat the H=32 design on an S-curve, contact switch and two rotations. Add the virtual passage score to the original H=32 trajectories. Retain ordinary final pose scores throughout.
- [ ] **[Exact pushing confirmation](docs/peano_confirmation.md).** Freeze all four teachers independently for each outcome. Test constrained PATCH against CCIL-MS on five fresh fits and 49 new offsets per phase, retaining ordinary PATCH, Direct, BC, shared starts, equal counts and clean-target controls. Implementation ready, pending full development review.
- [ ] **Learned pushing confirmation.** Repeat the locked comparison under shared standard and geometry-aware multistep dynamics after validating maneuver-specific training and validation data.

## 1C.0. Pendulum BC diagnosis

- [x] **Archived policy and refits.** Compare the expert controller, archived BC and clean single-action BC with 2, 4 and 8 nested demonstrations. Use checkpoints at 200, 800 and 3,200 updates from each fit, seeds 3321–3323. Nine fits, 27 checkpoint evaluations and the archive.
- [x] **Failure diagnosis.** Evaluate 64 clean resets, 512 disturbed branches per fit, zero-offset controls and 25 balance probes. Check expert-state versus policy-state action errors, local feedback near upright, saturation, coverage and motion. The archive reached upright on 64/64 clean starts but held it on 0/64. None of 2,338 slow near-upright training states moved away from equilibrium.

[Diagnostic review](results/PENDULUM_1C0_REVIEW.md) · [Report](runs/pendulum-bc-check/reports/5e10b55afe5ebf1c/report.md)

## 1C and 1D. Pendulum policies

**Question.** Can a policy stabilize the pendulum on its own after learning from the exact-dynamics corrections? Both policies are supervised regression MLPs. The separate website notebook uses FM.

- [x] **1C, single action.** Learn 64 state–torque pairs per accepted sequence. H=K=1.
- [x] **1D, action chunk.** Learn one 64-torque target at the perturbed start. H=B=64, K=4.
- [x] **Pilot and full in both families.** Pilot with 12 fresh resets and one seed. Full with 100 resets, five seeds (3321–3325), 10 base fits and 130 post-training fits. Eight demonstrations, 800 base updates and 400 additional updates. Compare clean resets, undisturbed handoffs and disturbed handoffs at steps 100 and 350 at four radii.

**Full disturbed results.** Counts of successful final holds out of 4,000 paired evaluations per policy. The same 800 branches recur across five fits. A hold requires the final 100 steps within ±8° of upright. Also track upright occupancy, capture time, torque saturation and paired changes relative to undisturbed handoffs.

| Supervision | 1C all | 1C shared | 1D all | 1D shared |
|---|---:|---:|---:|---:|
| Frozen base | 1 | Same base | 3 | Same base |
| Continued BC | 0 | Same control | 1 | Same control |
| Duplicate constrained PATCH sources | 1 | 0 | 0 | 1 |
| Copied expert targets at constrained PATCH inputs | 0 | 0 | 0 | 0 |
| Direct | 2,204 | 2,896 | 2,834 | 3,153 |
| Shooting | 3,241 | 3,213 | 3,353 | 3,315 |
| PATCH | 3,141 | 2,893 | 3,314 | 3,149 |
| Constrained PATCH | 3,345 | 2,893 | 3,422 | 3,154 |

The feedback expert held on 74% of the 800 disturbed branches. **All** uses each teacher's own accepted starts at B=64 (208 direct, 245 shooting, 180 PATCH, 279 constrained). **Shared** uses their 150 common starts. Constrained PATCH leads with all corrections and shooting leads on shared starts for both policy types in every seed. Intermediate states can still differ in 1C.

- [ ] **Optional execution control.** Compare K=1 and K=4 from the same 1D checkpoints for every supervision condition.
- [ ] **Optional shorter corrections.** Repeat both policy families and controls at B=16 with new all/shared training pools.
- [x] **[Peano development coverage](results/PENDULUM_COVERAGE_REVIEW.md).** Equal-count and pairwise shared starts. Late chunk hold was 65.43% versus 59.77% for constrained PATCH versus CCIL-MS with all labels. CCIL-MS led on shared starts.
- [x] **[Independent replication](results/PENDULUM_REPLICATION_REVIEW.md).** Five new demonstration and reset banks, five paired fits per bank. Repeat both architectures, all four teachers, controls, two-way and four-way intersections and equal counts.
- [ ] **Proposed learned-model extension.** Repeat student training with learned labels after checking physical recovery and sensitivity. Current 1C and 1D evidence uses exact dynamics.

[Runbook](docs/pendulum_students.md) · [Pilot](runs/pendulum-students-pilot/reports/9f508060cd8db721/report.md) · [Full report](runs/pendulum-students-full/reports/82eb75c430f942b3/report.md) · [By seed](runs/pendulum-students-full/reports/82eb75c430f942b3/by-seed.csv) · [Training pools](runs/pendulum-students-full/reports/82eb75c430f942b3/pools.csv)

## 2. Public Push-T

**Question.** Can an FM policy trained on one public demonstration recover around it using a WM trained on 165 demonstrations? We replay public Diffusion Policy v7 data in our local Pymunk reimplementation. Agreement with the official environment under changed actions is unverified.

### Preparation and Pilot A

- [x] **Replay audit and selection.** 206 episodes split into 165 training and 41 validation. Five eligible references in frozen order, 131, 124, 20, 160 and 195. Reference 195 lacks the alignment phase. [Audit](results/PUSHT_AUDIT.md) · [Frozen inputs](results/final/experiment-2/public-replay/README.md)
- [x] **Pilot A.** Seed 1, reference 131, one-step residual WM for 10,000 updates, FM base for 5,000. H=16, K=4, B=8. Cache 64 natural and 64 perturbation-assisted prefixes. Screen the first 10 of each across five phases. [Manifest](plans/pilot.json) · [Report](results/PILOT_A_REVIEW.md)
- [x] **Longer WM and paired repeat.** 100,000 updates, same policy and applied proposals. Selected checkpoints at 9,550 and 94,800 updates. Compare contact and multistep predictions, command effects and realized correction gains. [WM comparison](results/wm-100k/README.md) · [Physical replay](results/wm-100k/screen/README.md) · [Prediction videos](results/wm-100k/predictions/README.md)

| Teacher | Accepted at 10k → 100k | Physical comparison against unchanged commands |
|---|---|---|
| Straight PATCH | 8/20 → 4/20 | Helped at step 8 on 4 → 1 proposals |
| Direct rollout | 7/20 → 6/20 | Helped at step 8 on 3 → 3 proposals |
| Fixed action metric | 8/20 → 4/20 | Solver diagnostic only |
| Shared-WM one-step CCIL | 10/10 → 10/10 | Separate predecessors and coverage diagnostic only |

**Hold point.** No accepted direct or PATCH correction reduced physical pose error at the four-step replanning point under either budget. Better prediction on recorded trajectories alone did not resolve this. The public study has no augmented-policy outcomes.

### Remaining single-demonstration study

- [ ] **Proposed diagnosis before expansion.** Check action-effect derivatives, weak singular directions, changes of contact and possible controller lag. Compare K=4 with B=8 versus a correction ending at replanning. Test a geometry-aware, multistep WM on public Push-T. So far this WM variant ran only in 1B.
- [ ] **Pilot B, on hold.** Complete the remaining 54 proposals per condition and corresponding CCIL draws for the chosen protocol. Post-train for 2,500 updates, then evaluate approach and contact on a 3×3 grid with two draws per point.
- [ ] **Optional intermediate run.** One reference × five seeds with the full architecture and budget.
- [ ] **Full, on hold.** Original design of five references × five training seeds, with a separate one-demo policy per reference and a shared WM per seed. Use 40,000 WM, 20,000 base and 10,000 post-training updates. Generate 1,000 proposals per condition and screen 25 per condition first. If the pilot changes the protocol, reserve 131 for development and revisit the reference count. Only four other eligible references remain.

**Methods for Pilot B and full.** Apply the same comparisons separately to natural and assisted training queries. Start students from identical FM weights and match optimizer updates, clean examples and noise.

| Student | Training comparison |
|---|---|
| Frozen base and continued BC | Original policy and equal-update demonstration-only control |
| Source-matched duplication | Repeat original examples for PATCH, direct and CCIL source frequencies, plus the paired cohort |
| Copied targets | Use PATCH inputs with the original expert commands |
| One-step CCIL with shared WM | Generate its own predecessor and disturbed first action, followed by the expert suffix |
| Direct rollout and straight PATCH | Compare all accepted proposals at equal attempts and separately their shared accepted IDs with identical sampling |

- [ ] **Evaluation.** Nominal reset, unperturbed expert prefix, fresh learner prefix and controlled disturbances. Full grid covers approach, contact, push, rotation and alignment with 7×7 offsets and five paired draws. Report peak coverage, recovery at coverage ≥0.95, time to recovery, achieved position and velocity errors, failure counts and paired intervals.
- [ ] **Optional variants.** Equal accepted counts across generators, stricter solver, held-out sign-changing impulse and PATCH via an independently estimated mean prefix. Fixed-metric students belong to the competitive benchmark. Fixed metric in Pilot A was a diagnostic.
- [ ] **Contingency only.** If public replay becomes unsuitable, the [native reference protocol](docs/data.md) re-records the targets from simulator resets. Keep the public WM split and label the new reference cohort separately.

[Run sequence](RUN_PHASE1.md) · [Methods](docs/study.md) · [Screen metrics](docs/diagnostics.md) · [Pilot settings](configs/pilot.json) · [Full settings](configs/push.json)

## 3. PandaPickCube

**Question.** Does corrective training help through grasping and lifting when the teacher has privileged differentiable physics?

- [x] **Native MuJoCo demonstration baseline.** Generate 64 successful scripted inverse-kinematics demonstrations in the small workspace. Train and evaluate an FM policy predicting eight actuator targets and executing four. The demonstration uses a lift above 10 cm and final center error below 4 cm. The checked notebook is separate from the single-reference research comparison.
- [x] **Implementation and local integration.** MJX-JAX float64 dynamics include servo targets, saturation, solver state and all four substeps. Local replay, command derivatives, contact, rank, representative solves, tiny FM fits, paired evaluation, videos and reports checked. No policy performance claim follows from the fixture.
- [ ] **Peano pilot.** Audit native and MJX replay. Inspect directional derivatives at and away from clipping. Review corrective yield and native transfer in approach, closure and lift before training students.
- [ ] **Single-reference policy study.** Compare frozen FM, equal-update continued BC, CCIL-MS, Direct, PATCH, constrained PATCH, source duplication and copied targets. Include matched PATCH/Direct and constrained PATCH/CCIL-MS training IDs. Five full fits use H=B=8 (160 ms) and K=4 (80 ms).
- [ ] **Paired recovery maps.** Apply lateral disturbances before grasp, during closure and during lift. Track grasp formation, lift and drops. Score autonomous success within 3 cm of target throughout the last 0.2 s.
- [ ] **Optional baseline check.** Repeat collection and native FM evaluation in the wider Playground workspace.

[Peano study](docs/panda_study.md) · [Native baseline](docs/panda.md) · [Bundled demonstrations](experiments/panda/data/panda.npz) · [Draft protocols](paper/appendix/protocols.tex)

## 4. Competitive benchmarks

**All pending.** These studies train the policy and WM with the same demonstration budget. The paper's large table belongs here. Neither the single-demonstration controls nor the small Push-T screen supplies these scores.

### FM methods for every task and budget below

| Method | What to compare |
|---|---|
| Behavioral cloning | Demonstrations alone, matched training exposure |
| Duplicated demonstrations | Repeat selected clean source windows |
| Copied expert targets | Original expert actions at PATCH-generated inputs |
| Reference CCIL | Published approach with its own continuity-regularized WM |
| Shared-model CCIL | One-step predecessor generator using the same WM as PATCH |
| Multistep CCIL | Our macro-action variant, perturb a block, preserve its last command and solve for a predecessor |
| Direct rollout optimization | Constrained projection on the given query |
| Fixed action metric | Action-only transport on the same query |
| PATCH | Straight rollout-metric transport |

The draft proposes training each benchmark student from a matched initialization for 100,000 updates. It uses five fit seeds, 100 reset IDs per seed and paired uncertainty estimates. Confirm this protocol before launching.

- [ ] **Push-T 41/41.** Nested 41 training demonstrations for both policy and WM. Evaluate nominal resets and post-contact target offsets.
- [ ] **Push-T 165/165.** Repeat the same matrix on all 165 training episodes. Both budgets use 41 separate validation episodes. Report success, peak coverage and failure to make contact.
- [ ] **Push-T coverage and horizon comparison.** Use paired handoffs and compare achieved pose and arrival-velocity errors. Contrast one-step CCIL with longer corrections for positional coverage and velocity recovery.
- [ ] **Meta-World CoffeePush.** All nine FM methods, 50 demonstrations.
- [ ] **Meta-World CoffeePull.** Same methods and budget.
- [ ] **Optional Meta-World DrawerClose.** Same methods and budget.
- [ ] **Optional Meta-World ButtonPress.** Same methods and budget. The draft specifies ButtonPressTopdown. Confirm the exact task ID before collection.
- [ ] **Meta-World evaluation.** For each task compare clean execution and Gaussian observation and action noise (draft σ=0.05 in standardized units). Report success and return. The draft secondary return table highlights BC, reference CCIL, direct rollout and PATCH.
- [ ] **Diffusion Policy replication.** The current draft selects Push-T with 165 demonstrations and BC, reference CCIL, direct rollout and PATCH. Report peak coverage and success. Additional replication tasks are undecided.

[Roadmap, §9](prompt.md) · [Main benchmark table](paper/experiments.tex) · [Draft comparator and evaluation details](paper/appendix/protocols.tex)

## 5. World models and corrective labels

**Question.** When does solving the model's endpoint problem improve the physical trajectory and the learned policy?

- [x] **Early evidence.** Experiment 1A compared exact and learned pendulum dynamics, 1B compared exact and two learned pushing models, and 2 compared two WM budgets on paired public Push-T proposals. The larger matched-budget study below remains open.
- [ ] **Physical teacher comparison.** Start with 165/165 Push-T and repeat on Meta-World. Compare unchanged expert continuation, one-shot tangent linearization, direct action-only optimization, direct rollout optimization, fixed action-only transport and PATCH. Use the same reached state and commands through the handoff.
- [ ] **WM data and fidelity.** Vary WM quality and training data with base policy and prefix draws fixed. Compare exact versus learned dynamics where possible. Separate prediction of the query, expert replay, corrected endpoint, action-induced change and suffix.
- [ ] **Derivative tests.** Compare learned and exact endpoint derivatives on the arm and planar system. On Push-T use paired simulator perturbations, flag contact-sequence changes and inspect weak singular directions. Extend contact diagnostics to Panda as part of Experiment 3.
- [ ] **Horizon grid.** H=16, B in {4, 8, 16}, K in {2, 4, 8}. Compare gain at K when K ≤ B. Test closed-loop progress when the student replans before the correction ends.
- [ ] **Metric ablations.** Compare relative observation/action weights 0.1, 1 and 10. Remove the mixed history–action term while retaining the action block. Compare with full PATCH and the fixed metric.
- [ ] **Acceptance, calibration and cost.** Track model support, feasibility and rejections, realized improvements among accepted and all attempts, common accepted subsets, paired gains at K and B, suffix behavior, model and derivative calls and runtime. Compare predicted and realized gains by phase, including approach and contact.
- [ ] **Does consistency predict recovery?** Fit students using direct, straight PATCH and PATCH via an independently estimated mean prefix. At each Push-T anchor evaluate EERD on common held-out prefixes with fresh projections. Record projection failures. Compare paired changes in EERD, physical gain and student recovery by phase. This tests an association.
- [ ] **Exploratory Push-T ideas.** A simulator-based search for feasible corrections and a separately validated differentiable physics approximation were discussed. Neither is part of the current public-data comparison.

[Original teacher check and roadmap](prompt.md) · [Draft physical comparison and ablations](paper/appendix/protocols.tex) · [Diagnostic definitions](docs/diagnostics.md)

## Website demonstrations

These were checked locally for the independent [deployment repository](shift-demo.zip). Keep their scores separate from the research comparisons above.

- [x] **Pendulum notebook.** Eight demonstrations, base FM, continued demonstration-only FM and FM continued with corrections from a compact projected torque solver using exact dynamics. Compare on matched starts and noise.
- [x] **Panda notebook, step 5.** Native MuJoCo, scripted dataset, FM training, evaluation and playback.
- [ ] **Panda notebook, step 6.** Placeholder for privileged differentiable-physics augmentation and FM continuation after the research implementation is validated.
