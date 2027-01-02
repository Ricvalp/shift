# Peano · Pendulum coverage and stabilization

[Peano submission guide](peano.md) · [Study plan](experiment_plan.md#pendulum) · [Original policy comparison](pendulum_students.md)

**Next batch** · [Longer pushing horizons, four path tests and five independent pendulum datasets](peano_paths.md)

**Does the additional coverage of constrained PATCH lead to better autonomous stabilization than CCIL-MS?** The primary comparison uses a chunk policy with a 64-command prediction, four commands executed per decision and every accepted label. The single-command policy provides a second test.

## Launch from Peano

Use the checkout and activated environment in the submission guide. This study reconstructs the demonstrations and teacher records on Peano. It needs no workstation archive. Every task uses CPU. The solvers run independently in float64, and the students use the original CPU float32 training schedule. The scheduler packs multiple single-threaded processes into each allocation.

```bash
python -m experiments.peano plan pendulum --profile pilot --wandb online
python -m experiments.peano submit pendulum --profile pilot --wandb online \
  --out runs/peano/pendulum-pilot

# After the report job finishes
python -m experiments.peano status runs/peano/pendulum-pilot --verify
cat runs/peano/pendulum-pilot/report/report.md
```

The pilot checks the pipeline with two anchors, eight starts per anchor, one fit seed, 16 base updates, eight post-training updates, one equal-count subset and four evaluation resets. Where available, it takes one saturating and one unsaturated expert block. It excludes the duplicate and copied controls. The 42 tasks include eight independent solver tasks and 28 policies to evaluate. Use the full profile to estimate performance.

```bash
python -m experiments.peano plan pendulum --profile full --data-seed 3321 --wandb online
python -m experiments.peano submit pendulum --profile full --data-seed 3321 \
  --wandb online --out runs/peano/pendulum-d3321
```

Inspect the development run before confirmation. The archived 3321 study had 279 accepted constrained PATCH starts, 245 shooting starts, 243 in the pairwise intersection and 150 in the four-way intersection. Compare IDs as well as counts. The new run re-solves each correction and refits the policies so it can start from a clean clone. Differences in numerical libraries and hardware may affect the results. Keep any discrepancies visible.

After freezing the protocol, use independent demonstration and evaluation banks. Each submission can run alongside the others. Consider adding `--max-parallel 2` per submission if running all five at once to limit concurrent CPU and tracking clients.

```bash
(
  set -e
  for d in 3322 3323 3324 3325 3326; do
    python -m experiments.peano submit pendulum --profile full --data-seed "$d" \
      --wandb online --out "runs/peano/pendulum-d$d"
  done
)
```

`--data-seed` changes the eight training and two validation demonstrations, the spacing scale, and the independent reset and disturbance bank. The anchor indices and training direction streams follow the original design. The policy seeds default to 3321–3325 on each full dataset. Override them separately with `--seeds`. Treat each bank as one replication. Keep dataset 3321 separate from confirmation.

After all five fresh runs finish, print their combined Markdown report from the machine holding the completed runs.

```bash
python -B -m experiments.peano.pendulum_combine runs/peano/pendulum-d{3322..3326}
```

This read-only command verifies all completion receipts, rehashes the data, test bank and report directories, and checks for repeated demonstration banks or resets. Use `status --verify` to rehash the remaining checkpoints and traces. The primary interval is a paired Student’s t interval across five dataset means, conditional on the five common fit seeds. Inspect the individual dataset differences because the interval is approximate with so few datasets. A fallback makes the affected contrast unavailable.

## What runs in parallel

| Stage | Full tasks per dataset | Work |
|---|---:|---|
| Prepare | 1 | Construct demonstrations, the training query bank and frozen eligibility rules |
| Bank | 1 | Freeze test cases and expert reference scores |
| Base | 10 | Train a base BC checkpoint for each architecture and fit seed |
| Teachers | 200 | Solve 50 anchors × four methods independently, eight queries per anchor |
| Labels | 1 | Audit every restart and accepted trajectory, build training subsets |
| Students | 240 | Evaluate ten frozen bases and fit and evaluate 230 independent continuations |
| Report | 1 | Check pairing, reduce saved trajectories and create playback |

Bank, base and teacher tasks can start together after preparation. Every continuation loads the same parent checkpoint as its paired controls. Each task has a separate output directory. Verified completed tasks are reused by `resume`.

### Corrections and policy training

Exact dynamics, demonstration and correction torque limits ±3, and a 64-step endpoint are held fixed. The 400 training queries use two directions at each of four radii for each anchor. CCIL-MS uses the bounded shooting solver with eight initializations. Select the first model-valid restart in the original order and require it to pass the physical audits. A rejected selection cannot be replaced by a later restart. Direct optimization, ordinary PATCH (`lift`) and constrained PATCH (`constrained`) each run once per query. Teacher coverage counts accepted starts out of all attempted starts.

| Pool | Training support |
|---|---|
| `control` | Frozen base and equal-update continued BC |
| `natural` | Each teacher's full accepted set. Duplicate sources and copied actions use the constrained PATCH start IDs. |
| `pairwise` | Intersection of constrained PATCH and shooting IDs |
| `matched` | Intersection of all four teacher ID sets |
| `equal-0` to `equal-4` | Draw without replacement down to the smaller of the two natural counts. Reuse the smaller support in full. |

The five equal-count draws are fixed by dataset, replicate and method. Their sorted IDs are shared across architectures and fit seeds. Comparing natural with pairwise support adds back each teacher's exclusive starts. Equal counts isolate label quantity while allowing different starts. The single-action policies also see the intervening states of each accepted trajectory, so matched starts can still yield different training states.

Each full base trains for 800 updates on clean demonstrations. Each continuation trains for 400 more updates with batch size 512, learning rate 0.001 and width 128. Each augmented batch contains 256 paired clean examples and 256 secondary examples. Continued BC draws both halves from demonstrations. An empty pool falls back to continued BC and is marked in the report. Exclude such rows from claims about label quality. All policies use the last checkpoint. The report checks shared parent weights, sample order and exposure.

## Reading the report

Success requires **all final 100 pre-action states within 8° of upright**. Each full evaluation uses 100 resets, with the same 24 cases per reset for every policy. A policy acts autonomously after handoff. The reference expert is evaluated separately. The disturbance scale τ is the 95th percentile of scaled nearest-state distances from validation to training.

- **Late** is primary. Disturb the expert at step 350, then allow 150 steps. Average equally over 0.5, 1, 1.5, 2, 2.5, 3 and 4 times τ. The extra radii share the original direction for each reset. Inspect each radius in `summary.csv`.
- **Original** averages the four original radii at steps 100 and 350 with a common step-500 deadline. Its four late cases also enter Late. Keep the two analyses separate.
- **Duration** gives both handoff times 300 steps. Each branch includes the four original disturbance radii and a zero-offset control. The original clean reset and two undisturbed branches remain in the bank.

Start with `report/report.md` and `report/paired.csv`. The latter reports paired percentage-point differences and 95% bootstrap intervals over policy seeds and entire reset episodes within one dataset. The report averages equal-count repeats within each fit and episode before resampling. A single fit receives no interval. Per-fit rates, expert scores, occupancy and query counts are in `report/by-seed.csv`. The underlying episode means are in `report/by-episode.csv`.

- `data/`, `teachers/` and `labels/` retain demonstrations, solver traces, audits, exact support IDs and supervision arrays.
- `base/` and `policy/` retain the checkpoints and learning curves. Each evaluation saves individual outcomes and trajectories. `bank/` stores the shared cases and reference paths.
- `report/motion.html` compares the expert, continued BC, shooting and constrained PATCH for the lowest fit seed, first reset and late 2τ challenge, chosen before scoring. The `h1-hold.png` and `h64-hold.png` maps show training coverage and the late test hold fraction in angle–velocity space.
- W&B groups begin with `peano-pendulum-d<dataset>-`. Training and evaluation metrics appear in the individual runs. The report run includes coverage counts, paired late differences, maps and motion. Solver shards keep local traces. Check each `tracking.json` for upload status.
