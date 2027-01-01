# Peano · Differentiable planar pushing

[Submission and recovery](peano.md) · [Combined plan](experiment_plan.md#pushing) · [Physics and dynamics models](pushing_model.md) · [Original policy comparison](recovery.md#1b-shooting-comparison)

Use the checkout at `~/shift`. Each study starts from its tracked source. Experiment 1B generates its own reference, exploratory data and checkpoints. No transfer from the workstation or other simulator installation is required. Public Push-T is a separate experiment.

## Choose a study

| Study | Scientific question | Execution |
|---|---|---|
| `pushing` | Which rollout geometry and correction length improve final FM policy success? | Four-action prefixes, replan every four, exact dynamics by default. Compare corrections of 8 and 16 actions. |
| `k8` | What happens when training and deployment use eight actions before replanning? | Eight-action prefixes and corrections, standard geometry, exact dynamics and two learned models. |
| `pushing --confirm` | Does the frozen choice retain its advantage on fresh fits and handoffs? | Full profile, one explicit geometry and one horizon, independent initialization seeds, all three dynamics by default. |

All three predict 16 commands. In the full profile a seed owns one FM base trained for 5,000 updates on one demonstration. Its students start from the same raw and averaged weights, use a fresh optimizer, and train for 2,500 updates. Each augmented batch contains 64 clean examples and 64 examples from the given teacher. Continued BC draws all 128 from clean data. Each learned model sees the reference plus 127 exploratory trajectories and 32 separate validation trajectories. The pilot uses 1,500 base updates, 750 student updates, 24 proposals and 81 controlled trials. Use the pilot to check the pipeline.

The [local K=8 protocol](pushing_horizons.md) compared against archived CPU inputs from K=4. Peano trains from scratch on CUDA. Compare K=8 methods **within that study**. Hardware, a later handoff, changed training inputs and changed replan frequency can all affect comparisons with a previous CPU run.

## Methods and pairing

Development crosses PATCH and direct optimization with each geometry below. All geometries start from the standard rollout weights. The action cost, full-state endpoint scaling, feasibility tolerance of 10⁻⁶ and velocity bounds of ±0.25 m/s are identical. These weights apply only while generating labels.

| `--geometries` value | Change from standard |
|---|---|
| `standard` | Existing state and action normalization |
| `pose` | Scale T translation by 2 cm and orientation by 0.15 rad |
| `rotation` | Multiply squared angle and angular velocity costs by four |
| `replan` | Multiply the squared state cost at step four by four |

CCIL-MS uses our bounded shooting implementation with the expert start, a zero start and up to six random starts. Fixed-metric transport uses the action metric. Neither depends on the selected rollout weights, so each runs once per horizon, dynamics condition and fit seed. The two clean controls, frozen base and continued BC, run once per seed across all horizons and dynamics.

At each seed and dynamics setting, K=8 and confirmation add duplicate-source, copied-command and two pairs of shared-proposal controls. One pair compares PATCH with shooting and one compares PATCH with direct. Each pair uses its own exact intersection of accepted IDs. A zero-size training pool falls back to continued BC and is marked in the metadata. Treat such comparisons as unavailable for label quality.

### Full profile workload per seed

These counts are tasks. Slurm bundles multiple tasks per allocation. Values assume four teacher shards and the default dynamics choices.

| Study | Base and model fits | CPU teacher shards | Evaluated policies including shared controls |
|---|---:|---:|---:|
| Development, four metrics and two horizons | 1 | 80 | 22 |
| K=8 | 3 | 48 | 32 |
| Confirmation, standard metric only | 3 | 48 | 32 |
| Confirmation, selected alternative plus standard | 3 | 72 | 38 |
| Additional independent shooting horizon in confirmation | +0 | +12 | +3 |

In the K=8 study, the 32 unique policies give 12 policy rows per dynamics condition after the two shared controls are included. For each of six training times, the base policy supplies 16 prefix draws. Pair each draw with a perturbed version, giving 192 proposals per seed. The shard assignment keeps each pair together and has no effect on proposal order during training. All methods use the same proposals and evaluation noise within a seed.

## Selection and evaluation

Final success requires **both** T translation error ≤2 cm and wrapped angular error ≤0.15 rad at the last frame. Any-frame success is secondary. The primary split has 1,176 controlled trials per full fit. It covers three phases, 49 velocity offsets per phase and eight paired noise draws per offset. Keep the 24 natural handoffs and eight clean resets separate. Score differences across paired fits, since draws within a fit share one policy.

1. Use seeds 3321–3325 and the original grid for development. Rank designs within each method by mean final success. Record all tried settings, including failures.
2. Freeze the selected geometry and correction length before using `--confirm`. The confirmation seeds default to 4321–4325. If you changed development seeds, keep the two lists disjoint. The launcher automatically rejects the original 3321–3325 range during confirmation. The x offsets are 0, ±0.015, ±0.045 and ±0.075 m/s. The y offsets are −0.075, −0.050, −0.015, 0.005, 0.015, 0.045 and 0.075 m/s. Both axes have zero mean. All 49 requested offset pairs are new. Velocity clipping still applies. The zero control is a separate split with 24 trials. The reference and goal stay fixed.
3. Use `--shooting-horizon` to specify the independently selected CCIL-MS horizon. If it differs, the scheduler adds the three extra policies per fit shown above. The primary comparison uses each method's selected horizon. A second comparison at PATCH's horizon isolates the solver change. The same-horizon comparison always includes direct optimization. A selected alternative geometry also includes standard PATCH and standard direct. The paired CSV records the extra baseline as `Shooting B=...` and the same-horizon baseline as `Shooting`. An advantage on a single reference establishes local recovery evidence.

The summary tables use available fits only. Paired contrasts exclude any seed with a BC fallback on either side. Use the `excluded_seeds` column to review missing fits and the `operational_*` columns to inspect results with fallback. A claim of general superiority would require independent references.

## Artifact layout

- `inputs/s<seed>/base/` holds the deterministic dataset, FM weights, proposals and handoffs. The other input tasks fit WMs alongside the base and verify dataset identity before learned corrections.
- `teacher/s<seed>/<kind>/b<B>/<geometry>/<method>/<shard>/` contains an append-only candidate journal, physical audits, rejection counts and shooting restart logs where applicable. Training only reads the immutable candidate decisions. The first shard records a fixed example for visual inspection.
- `student/s<seed>/<kind>/b<B>/<geometry>/<policy>/` holds the exact cohort IDs, policy checkpoint for post-training, four evaluation archives, trial and summary CSVs, and a task-space replay at the same contact offset for each method. The method name `ReCHUNK` means PATCH. Shared controls use `shared/b0/standard/`.
- W&B groups begin with `peano-pushing-` or `peano-k8-`. Input and student runs log their curves and motion. Individual CPU shards use local logging to avoid hundreds of tracker sessions. The report combines verified outputs. On a retry, an interrupted fit replays its saved curve in a fresh tracking session.
