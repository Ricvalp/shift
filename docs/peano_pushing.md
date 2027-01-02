# Peano · Differentiable planar pushing

[Submission and recovery](peano.md) · [Combined plan](experiment_plan.md#pushing) · [Physics and dynamics models](pushing_model.md) · [Original policy comparison](recovery.md#1b-shooting-comparison)

**Next batch** · [Longer pushing horizons, four path tests and five independent pendulum datasets](peano_paths.md)

Use the checkout at `~/shift`. Each study starts from its tracked source. Experiment 1B generates its own reference, exploratory data and checkpoints. No transfer from the workstation or other simulator installation is required. Public Push-T is a separate experiment.

## Choose a study

| Study | Scientific question | Execution |
|---|---|---|
| `pushing` | Which rollout geometry and correction length improve final FM policy success? | Four-action prefixes, replan every four, exact dynamics by default. Compare corrections of 8 and 16 actions. |
| `pushing --intermediate` | Does teaching the next replan improve final success? | Compare two training windows with repeating the initial window. Standard geometry, K=4, B=16 and exact dynamics by default. |
| `pushing --constrained` | Does retaining corrections at velocity limits improve final policy success under broader training disturbances? | Exact dynamics, standard geometry, K=4 and B=16, with three assisted pulse radii. |
| `k8` | What happens when training and deployment use eight actions before replanning? | Eight-action prefixes and corrections, standard geometry, exact dynamics and two learned models. |
| `pushing --confirm` | Does the frozen choice retain its advantage on fresh fits and handoffs? | Full profile, one explicit geometry and one horizon, independent initialization seeds, all three dynamics by default. |

All studies predict 16 commands. In the full profile a seed owns one FM base trained for 5,000 updates on one demonstration. Its students start from the same raw and averaged weights, use a fresh optimizer, and train for 2,500 updates. Each augmented batch contains 64 clean examples and 64 examples from the given teacher. Continued BC draws all 128 from clean data. Each learned model sees the reference plus 127 exploratory trajectories and 32 separate validation trajectories. The pilot uses 1,500 base updates, 750 student updates, 24 proposals and 81 controlled trials. Use the pilot to check the pipeline.

The [local K=8 protocol](pushing_horizons.md) compared against archived CPU inputs from K=4. Peano trains from scratch on CUDA. Compare K=8 methods **within that study**. Hardware, a later handoff, changed training inputs and changed replan frequency can all affect comparisons with a previous CPU run.

## Intermediate supervision

The five-seed development run gave similar autonomous final success for standard PATCH and CCIL-MS at B=16. PATCH gave better average full-state recovery at step four on jointly accepted starts. Test whether giving the policy a target at that point helps it finish the task.

**Primary comparison.** Compare PATCH and CCIL-MS with intermediate supervision on final controlled success using all accepted starts, the same number of proposals and the original five development seeds. Hold the metric, maneuver, prediction and execution lengths, disturbance distribution and evaluation grid fixed. Inspect both methods' gains over their respective repeat controls. Use the fresh confirmation grid only after choosing the protocol.

Let `q = t + 4` be the end of the learner prefix. Every accepted correction gives a first example at the disturbed state at q. In the second example the policy gets either that same state and target again or the state reached by applying the first four **corrected** commands with the teacher. With B=H=16 the latter target contains the remaining 12 corrected commands followed by the four demonstrated commands at `[q+16:q+20]`. Thus both targets have 16 commands. Deployment always replans after four.

| Full post-training batch | Demonstration | First window at q | Second window at q+4 |
|---|---:|---:|---:|
| Continued BC | 128 | 0 | 0 |
| Repeat | 64 | 64 | 0 |
| Intermediate | 64 | 32 | 32 |

Within a teacher and training pool, both arms draw the same proposal IDs with replacement in the same order. Only the last 32 augmented positions change. They use the same initialization, clean draws, flow times, noise and optimizer budget. Each teacher is run once on 192 proposals per seed. The two arms share accepted IDs and use the same suffix check through q+20. The check compares the teacher's continuation from its numerical endpoint with the continuation from its target, at tolerance 0.001 in scaled state distance. A failure is recorded as `extended_suffix` in the teacher journal and excludes that source from both arms. Compare against the repeat arm of this run because the previous study did not require the extra suffix. Physical replay has no role in selecting labels. With learned dynamics the query at q+4 also comes from the teacher.

Each seed has 20 evaluated policies. The frozen base, continued BC, duplication of clean sources and copied expert commands at disturbed states each run once. Both training schemes apply to PATCH, CCIL-MS, Direct and Fixed on all accepted starts. They also apply to both sides of the PATCH/CCIL-MS and PATCH/Direct intersections. Shared starts align the initial queries. The teachers can reach different states four commands later.

Use the [pilot and full commands](peano.md#intermediate-supervision). The report verifies both blocks of `windows.npz` against the teacher journals and the expert timeline before aggregating. The label count is the number of unique proposals. The training window count is twice that number for a nonempty two-window policy.

- In `report/summary.csv` and `report/deltas.csv`, filter on `split=controlled` and `supervision=intermediate` for the primary comparison. The raw names are `ReCHUNK` and `Shooting`. The two clean controls, copied and duplication rows use `single`.
- `report/effects.csv` gives the change in percentage points when switching from repeat to intermediate. The interaction subtracts the CCIL-MS gain from the PATCH gain within each fit. A positive interaction means PATCH benefited more. Compare the actual final rates separately. The `matched` rows use the pairwise intersection. `effects_by_seed.csv` stores differences as fractions. The report excludes BC fallbacks and gives their operational scores in the CSVs.
- Check `report/eligibility.csv` for the extra suffix rejections and the final number of accepted proposals per teacher and fit.
- In the W&B group beginning with `peano-pushing-intermediate-`, open the report run for `summary/`, `deltas/` and `effects/`. The paired video and `report/motion.html` show the first fit, contact phase, zero x offset, largest positive y offset and first draw. Student runs also log individual contact replays.

## Constrained pushing

[Run the pilot and full study](peano.md#constrained-pushing). The primary question is whether using all accepted corrections from constrained PATCH improves **autonomous final success** over CCIL-MS at the same training radius. Compare against ordinary PATCH and continued BC as well. Report all three radii on the same development grid. Each fit uses one demonstration, exact dynamics, standard geometry, H=B=16, K=4 and a single training window at the initial disturbed state.

The [step budget diagnostic](peano.md#constrained-pushing-step-budget) isolates one source of lost coverage. Only the bounded integrator's accepted-step limit changes from 128 to 512 and then 2,048. Each retry starts from the original proposal and checks the homotopy parameter at the earlier stopping points. Dynamics, action bounds, correction length, tolerances and acceptance rules stay fixed. Coverage uses every original proposal at that radius as its denominator. Summed retry seconds charge each solve that actually ran. The fixed-budget cost estimate counts each proposal once, replacing the original cost with that of the last applicable retry. Neither quantity measures elapsed cluster time. Policy success requires a separate study.

### Policy refits at 512 steps

[Submit the refits](peano.md#constrained-pushing-policy-refits) after the verified 512-step retry. The question is whether constrained PATCH beats CCIL-MS on autonomous final success when they cover **exactly the same training starts**. The limit of 512 applies to the bounded teacher integrator. Each student still predicts 16 actions and deploys four before replanning.

1. Reconstruct the constrained PATCH training data in ascending proposal ID order. Keep all original successes and insert only the newly accepted 512-step corrections. Check the original training windows against the journals and require all 192 query states per fit and radius to match full-bank CCIL-MS exactly. No teacher runs again. The original 128-step comparison remains available.
2. Restart only the affected students from their own 5,000-update FM base, including raw and EMA weights. Use the original optimizer setup, 2,500 post-training updates and batches of 64 clean and 64 corrective examples. The full-bank CCIL-MS and new constrained PATCH policies use the same draws and proposal order. The launcher checks the final training generator state and example counts. The old 128-step pools had fewer proposals where coverage changed, so their sampled IDs can differ.
3. Use the same handoffs and deployment noise for all policies. Compare constrained PATCH at 512 against the original full-bank CCIL-MS, constrained PATCH at 128, ordinary PATCH and continued BC. Each fit contributes 1,176 controlled trials per policy, with any-frame success secondary. Re-score archived trajectories and keep natural handoffs and clean resets separate. The four unchanged fits at 25 mm/s contribute zero to the 512 minus 128 contrast. Only seed 3324 changes there. Every fit changes at 50 and 80 mm/s.
4. Report all three training radii. Use paired differences across five fits and descriptive 95% intervals. The same demonstration and development grid recur across radii. Fresh fits and handoffs are still needed for confirmation. The archived all-accepted CCIL-MS control now also serves as the pairwise matched control. The older three-method equal-count comparison uses different pools and stays separate.

In `report/deltas.csv`, filter on `split=controlled` and `comparator=CCIL-MS` for the primary differences in percentage points. Use `comparator=Constrained PATCH (128)` to measure the effect of filling the missing labels. The contact clips show fit 3324, the one fit with refits at all three radii, on the same first draw at zero x and maximum positive y offset.

### Paired training disturbances

For each of six source times, draw 16 four-command prefixes from the same frozen base in the full profile, two in the pilot. Pair each prefix with an assisted copy. Add one constant two-dimensional velocity offset to all four commands. Its direction is uniform and its magnitude is the radius times the square root of a uniform draw on [0,1]. This samples a disk uniformly by area. Scale the **same** unit-disk draw by 0.025, 0.050 or 0.080 m/s, then limit each command component to ±0.25 m/s. These are maximum requested offsets. The actual change can be smaller and can vary across the four commands after clipping.

All three teachers see the same 96 natural and 96 assisted prefixes at a given full radius. The natural half repeats across radii. The input archive stores requested and applied commands in `proposals-r025.json`, `proposals-r050.json` and `proposals-r080.json`. The report checks pairing across banks and links each solver decision to a digest of its radius and proposal. Each method retains the same endpoint tolerance and eligibility checks. Physical audit scores never enter selection.

### Velocity constraints

Ordinary PATCH rejects a path if adaptive integration cannot respect the command box. Constrained PATCH first uses that same solver. Only a terminal bound rejection triggers a fresh continuation from the demonstrated block along the same prefix path. Every accepted ordinary correction must be preserved. The report checks this condition against the returned commands and physical outcomes. A temporary rejected integration trial followed by a successful smooth solution needs no retry.

On the retry, commands are normalized by 0.25 m/s. Each predictor solves a quadratic program for the local rollout metric with the linearized endpoint and all 32 scalar command bounds. A local nonlinear projection restores the endpoint while enforcing the same box. Two half steps and a full step estimate integration error. The solver checks equality residuals, stationarity, dual signs and complementarity. A bound can enter or leave the active set. There is no final clipping of corrective labels. The journals retain both attempts, costs, rejection reasons and residual diagnostics. A failed local solve cannot establish global infeasibility.

CCIL-MS keeps its standard bounded shooting protocol with up to eight starts. Proposal counts and post-training budgets are equal. Teacher computation can differ, so report time and model and derivative calls including unsuccessful attempts. An increase in accepted labels is useful evidence about coverage. The primary metric still comes from executing the trained policy.

### Policies and analysis

One base and one continued BC policy are shared across radii per fit. Each radius evaluates ten additional policies with the same post-training budget, test handoffs and deployment noise.

| Training pool | Policies per radius | Comparison |
|---|---:|---|
| All accepted | 3 | Each method uses every label it accepts from the same attempts |
| Pairwise shared | 4 | Each PATCH variant and CCIL-MS train separately on their common proposal IDs |
| Equal count | 3 | Each method draws as many distinct IDs as the smallest accepted pool |

The two PATCH variants have identical corrections on their common starts by construction. The ordinary PATCH policy already represents this shared pool. The equal-count control uses one deterministic ranking per fit, keyed by proposal ID, shared across methods and radii. Take the first eligible IDs without replacement and restore proposal order for training. The resulting pools can have different membership. This is a single subsample per fit. Every policy with an empty pool receives continued BC and an explicit fallback flag.

- Read `report/report.md` first. Use `summary.csv` and `deltas.csv` with `split=controlled` for the primary outcome. The `pulse_mm` field is the training radius in mm/s. Empty radii denote shared controls. Comparisons include each method at 50 and 80 against its own 25 mm/s reference. `seeds.csv` and `paired.csv` retain fit-level rates, trial wins and losses. Fallback comparisons are excluded from label-quality estimates and included in operational scores.
- `pulses.csv` gives mean requested and applied velocity changes over individual commands and counts of prefixes with any clipped component. `coverage.csv` reports attempts, acceptance, retries, successes after retry, active components and cost by fit and prefix type. `overlap.csv` counts gained, lost and common starts and gives paired physical recovery on common acceptances. `rejections.csv` breaks down failure reasons. Keep natural and assisted rows separate when interpreting a radius effect.
- `windows.npz` in each nonempty augmented policy directory contains the exact selected states and commands in sampler order. The report checks these against the teacher journals and independently scores the saved policy trajectories. All fits share a single reference. Intervals describe paired differences across fit seeds.
- In the W&B group beginning with `peano-pushing-constrained-`, open the report run for `summary/`, `deltas/`, `coverage/`, `overlap/` and `pulses/`. The three `motion/contact-r*` clips and `report/motion.html` compare the expert and all three primary policies on the same first-fit contact handoff, zero x offset, largest positive y offset and first draw.

## Methods and pairing

Development crosses PATCH and direct optimization with each geometry below. All geometries start from the standard rollout weights. The action cost, full-state endpoint scaling, feasibility tolerance of 10⁻⁶ and velocity bounds of ±0.25 m/s are identical. These weights apply only while generating labels.

| `--geometries` value | Change from standard |
|---|---|
| `standard` | Existing state and action normalization |
| `pose` | Scale T translation by 2 cm and orientation by 0.15 rad |
| `rotation` | Multiply squared angle and angular velocity costs by four |
| `replan` | Multiply the squared state cost at step four by four |

CCIL-MS uses our bounded shooting implementation with the expert start, a zero start and up to six random starts. Fixed-metric transport uses the action metric. Neither depends on the selected rollout weights, so each runs once per horizon, dynamics condition and fit seed. The two clean controls, frozen base and continued BC, run once per seed across all horizons and dynamics.

At each seed and dynamics setting, the intermediate, K=8 and confirmation studies add duplicate-source, copied-command and two pairs of shared-proposal controls. One pair compares PATCH with shooting and one compares PATCH with direct. Each pair uses its own exact intersection of accepted IDs. A zero-size training pool falls back to continued BC and is marked in the metadata. Treat such comparisons as unavailable for label quality.

### Full profile workload per seed

These counts are tasks. Slurm bundles multiple tasks per allocation. Values assume four teacher shards and the default dynamics choices.

| Study | Base and model fits | CPU teacher shards | Evaluated policies including shared controls |
|---|---:|---:|---:|
| Development, four metrics and two horizons | 1 | 80 | 22 |
| Intermediate supervision, one horizon and exact dynamics | 1 | 16 | 20 |
| Constrained pushing, all three radii | 1 | 36 | 32 |
| K=8 | 3 | 48 | 32 |
| Confirmation, standard metric only | 3 | 48 | 32 |
| Confirmation, selected alternative plus standard | 3 | 72 | 38 |
| Additional independent shooting horizon in confirmation | +0 | +12 | +3 |

In the K=8 study, the 32 unique policies give 12 policy rows per dynamics condition after the two shared controls are included. For each of six training times, the base policy supplies 16 prefix draws. Pair each draw with a perturbed version, giving 192 proposals per seed. The shard assignment keeps each pair together and has no effect on proposal order during training. All methods use the same proposals and evaluation noise within a seed.

## Selection and evaluation

Final success requires **both** T translation error ≤2 cm and wrapped angular error ≤0.15 rad at the last frame. Any-frame success is secondary. The primary split has 1,176 controlled trials per full fit. It covers three phases, 49 velocity offsets per phase and eight paired noise draws per offset. Keep the 24 natural handoffs and eight clean resets separate. Score differences across paired fits, since draws within a fit share one policy.

1. Use seeds 3321–3325 and the original grid for development. Rank designs within each method by mean final success. Record all tried settings, including failures.
2. Freeze the selected geometry and correction length before using `--confirm`. The confirmation seeds default to 4321–4325. If you changed development seeds, keep the two lists disjoint. The launcher automatically rejects the original 3321–3325 range during confirmation. The x offsets are 0, ±0.015, ±0.045 and ±0.075 m/s. The y offsets are −0.075, −0.050, −0.015, 0.005, 0.015, 0.045 and 0.075 m/s. Both axes have zero mean. All 49 requested offset pairs are new. Velocity clipping still applies. The zero control is a separate split with 24 trials. The reference and goal stay fixed.
3. Use `--shooting-horizon` to specify the independently selected CCIL-MS horizon. If it differs, the scheduler adds three extra policies per fit, or six with intermediate supervision. The primary comparison uses each method's selected horizon. A second comparison at PATCH's horizon isolates the solver change. The same-horizon comparison always includes direct optimization. A selected alternative geometry also includes standard PATCH and standard direct. The paired CSV records the extra baseline as `Shooting B=...` and the same-horizon baseline as `Shooting`. An advantage on a single reference establishes local recovery evidence.

The summary tables use available fits only. Paired contrasts exclude any seed with a BC fallback on either side. Use the `excluded_seeds` column to review missing fits and the `operational_*` columns to inspect results with fallback. A claim of general superiority would require independent references.

## Artifact layout

- `inputs/s<seed>/base/` holds the deterministic dataset, FM weights, proposals and handoffs. The other input tasks fit WMs alongside the base and verify dataset identity before learned corrections.
- `teacher/s<seed>/<kind>/b<B>/<geometry>/<method>/<shard>/` contains an append-only candidate journal, physical audits, rejection counts and shooting restart logs where applicable. Training only reads the immutable candidate decisions. The first shard records a fixed example for visual inspection.
- `student/s<seed>/<kind>/b<B>/<geometry>/<policy>/` holds the exact cohort IDs, policy checkpoint for post-training, four evaluation archives, trial and summary CSVs, and a task-space replay at the same contact offset for each method. The method name `ReCHUNK` means PATCH. Shared controls use `shared/b0/standard/`.
- W&B groups begin with `peano-pushing-` or `peano-k8-`. Input and student runs log their curves and motion. Individual CPU shards use local logging to avoid hundreds of tracker sessions. The report combines verified outputs. On a retry, an interrupted fit replays its saved curve in a fresh tracking session.
