# Pendulum saturation study · workstation runbook

This is an opt-in extension of experiment 1A. Use the repository root and the existing Python 3.11 environment. It has its own entry point, manifests, per-anchor locks, receipts, reports and checkpoint directory. The old 61-condition study is never launched or edited. No Slurm resources are needed. Read the [oracle derivation](pendulum_oracle.md), [solver notes](pendulum_methods.md), [local study](pendulum_scaling.md) and [v1 dictionary](../experiments/boundary/dictionary.md).

## 1. Check the environment, audit and preview

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pip check
python -B -m experiments.boundary --help
python -B -m experiments.boundary audit \
  --source runs/pendulum-full --comparison runs/pendulum-torque4
python -B -m experiments.boundary directions oracle limits methods margin \
  sensitivity paths fixture panel scaling mismatch utility report --profile full --plan
df -h .
```

The audit prints JSON without writing. Check `ignored`, the verified file inventories, data equality, `same_bank`, `same_policy`, `matched_starts`, rates and gained/lost IDs before calling this a paired reproduction. The baseline uses the completed base and exact receipts only. Pending cells in the sweep have no role. The historical torque extension stored no second archive and omitted restart indices. It is recognized by its source fingerprint and parent receipts. The local run records D=3, C=4, S=3, P=3. It did not recollect D=4 demonstrations. The original upper limit, solver normalization, BC fit and replay clipping are distinct. Historical comparisons with other verified full layouts are audited by keys, arrays and metadata. Unrecognized or missing layouts give unknown status.

The preview does no work and never opens a tracker. Counts are upper sizes before checking pilot strata or completed shards. A full single-proposal method has 400 starts, 2,800 start–horizon pairs and 2,400 multistep pairs. Each physical legacy cell also has eight shooting restarts per pair. Shared references are computed by window. The split oracle and local fresh projections can be expensive. Time an anchor before allocating more workers.

If the original inputs are unavailable, add `--reconstruct` to **every** command in a fresh tree. That recreates the full D=3 protocol from the stated reset generator. Keep it separate from historical evidence. A different `--data-seed` automatically uses reconstruction. Do not mix the legacy pilot with this pilot.

## 2. Run the checks

```bash
python -m pytest -q tests/test_boundary*.py tests/test_pendulum_torque.py
python -m pytest -q scientific_checks/test_boundary_oracle.py -rs
python -m pytest -q scientific_checks/test_boundary_methods.py -rs
python -m pytest -q scientific_checks/test_boundary_scaling.py -rs
python -m pytest -q scientific_checks/test_boundary_workflow.py -rs
```

Only the first line uses invented software fixtures. The scientific suite invokes the simulator, inverse and derivative checks, bounded methods, analytic laws, a single-start workflow in a temporary directory, and a matched subset of the historical lifts. For other historical locations set `SHIFT_MASTER` and `SHIFT_RELAXED`. Check for a skipped historical test. Resolve discrepancies before interpreting a larger run. No check requires reproducing a particular recovery percentage.

## 3. Pilot on the actual master bank

Use Bash arrays for the remaining commands. Keep the same settings on resume.

```bash
pilot=runs/boundary-pilot
p=(--profile pilot --out "$pilot" --workers 4 --resume)
python -m experiments.boundary prepare directions oracle limits methods report \
  "${p[@]}" --cells d3c3s3 d3c4s3 d2.5c3s3
cat "$pilot/$(cat "$pilot/LATEST")/report.md"
cat "$pilot/$(cat "$pilot/LATEST")/initial.csv"
python -m experiments.boundary fixture panel scaling report "${p[@]}"
cat "$pilot/$(cat "$pilot/LATEST")/scaling.md"
```

The pilot freezes all 50 windows and 400 starts before selecting two windows, first saturated and first slack over 64 commands if both exist. It keeps direction 0 at 0.5τ and 4τ, with B=1,2,8,32,64. It retains full solver budgets. E3 uses the complete first-order panel and up to two eight-direction tasks. Check the receipt snapshot, `inventory.csv`, reasons, `references.csv`, unresolved and budget-limited rates, `reproduction.csv`, trajectory plots and `motion.html`. A pure shifted method can be unavailable. That remains an outcome. Test the separate optional downstream step with `python -m experiments.boundary utility report "${p[@]}"` only if you want to fit the capped policy here too.

## 4. Primary paired evidence

```bash
run=runs/boundary-full
f=(--profile full --out "$run" --workers 4 --resume)
primary=(--cells d3c3s3 d3c4s3 d2.5c3s3)
python -m experiments.boundary prepare directions "${f[@]}"
cat "$run/prepare/expert.csv"
python -m experiments.boundary oracle report "${f[@]}" "${primary[@]}" --anchors 0 --no-figures
cat "$run/$(cat "$run/LATEST")/reachability.csv"
python -m experiments.boundary oracle report "${f[@]}" "${primary[@]}" --no-figures
python -m experiments.boundary limits report "${f[@]}" "${primary[@]}"
r="$run/$(cat "$run/LATEST")"
cat "$r/report.md"
cat "$r/initial.csv"
```

The first oracle call is a cost and numerical check. Inspect failures, inverse work and conservative unresolved counts. The next call reuses it. Before adding methods, check that the full denominators are present and read `history.json`, `reproduction.csv`, `paired.csv`, `failures.csv` and `contradictions.csv`. The latter should be empty. Any conflict between a witness and a matching numerical exclusion blocks that report. A successful rerun can still differ from the historical reference. Inspect changed keys, tolerances, environment and actions before drawing conclusions.

### Control cells and solver ablations

```bash
python -m experiments.boundary oracle limits report "${f[@]}" --cells d2.5c2.5s3 d2.5c4s3
python -m experiments.boundary limits report "${f[@]}" --cells d3c3s4 d3c4s4
python -m experiments.boundary methods report "${f[@]}"
python -m experiments.boundary sensitivity margin report "${f[@]}" --no-figures
python -m experiments.boundary paths report "${f[@]}" --from-stages limits methods sensitivity --no-figures
```

All default legacy solver comparisons run at S=3. Only lift and direct are repeated for the two S=4 controls. Inspect the four-cell `crossover.csv`, `by-radius.csv`, `strata.csv`, pure shared availability, fallback branches and reference cost. The ordinary and shifted direct comparators have the same box and metric. Only the shifted direct uses the focused panel. `sensitivity` halves the constrained maximum step and compares against saved ordinary constrained runs. `margin` brackets minimum torque at each D on the focus panel. `paths` independently checks failed intermediate and final pairs after teacher generation. Compare like events in `paths.csv`. A feasible sample cannot establish feasibility of the entire path.

### Local consistency, independently of coverage

```bash
python -m experiments.boundary fixture panel report "${f[@]}"
cat "$run/scaling/fixture/finite-qp.json"
cat "$run/scaling/panel/selection.json"
python -m experiments.boundary scaling report "${f[@]}" --scales w0-j0
python -m experiments.boundary scaling report "${f[@]}"
```

Inspect the analytic two-atom counterexample, independently optimized three-atom coefficient, eligible windows, derivative checks and raw pair precision before launching all scales. A missing window stays missing. The confidence checks use full product laws. Inspect `scaling-unavailable.csv`, `scaling-refinement.csv`, `scaling-slopes.csv` and `scaling.md`. Large noise or unstable refinement precludes a slope claim. The optional physical eight-atom QP is limited to ten active rows. The continuous prediction is separate.

### Analytic mismatch and downstream utility

```bash
python -m experiments.boundary mismatch report "${f[@]}" --cells d3c3s3
python -m experiments.boundary mismatch report "${f[@]}" --cells d2.5c3s3
python -m experiments.boundary paths report "${f[@]}" --from-stages mismatch --no-figures
python -m experiments.boundary utility report "${f[@]}"
```

Check `mismatch.csv` and `decomposition.csv` before downstream evaluation. The focus is the first two saturated and first two slack windows, alternating in bank order, filling missing slots by increasing anchor. The same 32 starts, B=8,32,64 and D-specific physical targets are used for g offsets ±2% and ±5% under both target rules. Zero reuses exact lift, direct, shared and constrained rows on the same starts. `paired.csv` compares these by key and reports unmatched counts. No fit or rollout from a learned world model enters these tests. The optional CCIL checkpoint extension and any fit grid are outside this analytic diagnostic.

`utility` is the only stage requiring PyTorch. It reuses the verified original BC weights for D=3, or fits once for a reconstruction, and fits a separate clean D=2.5 policy on CPU. It reuses the original training-only normalization, seed 3321, 100 epochs and final checkpoint selection. Training validation uses the original ±3 convention. Actual deployment applies P to the raw prediction, limited by C, symmetrically in both branches. A corrective block always executes under C. The primary C comparison fixes BC. Across D, the demonstrations, trajectories and BC all change. Utility cannot establish a student-training result. Omitting `utility` leaves those fields blank. All other primary evidence and the precision study can be collected without BC.

## 5. Reporting, playback and optional W&B

```bash
python -m experiments.boundary report "${f[@]}"
r="$run/$(cat "$run/LATEST")"
cat "$r/report.md"
ls "$r"
# With the LaTeX and Poppler tools listed in results/ICML_FIGURES.md
python -m experiments.boundary report "${f[@]}" --paper
```

Reports read completed artifacts only. Each distinct input snapshot or figure mode produces a new receipt under `reports/`. `LATEST` updates after success. Reports cover the entire verified snapshot even after a subset command. `--no-figures` writes tables and notes only. Open `motion.html` in the figure report. Inspect the PDF and PNG pairs at final size. A strip diagram uses the first retained start of the first focus window at B=32 or 64. Its paths are returned proposals, including rejected proposals. For motion at B=64 the order is direct, lift, shooting, unchanged, using the first available sequence and showing combined separately when available. The mismatch example is the D=3, +5% replay target. No physical outcome determines these choices. See `displays.csv` for status.

Tracking defaults to disabled even if legacy tracking environment variables are set. To mirror a stage or report, install the pinned optional SDK before creating the run and append `--wandb online` or `--wandb offline` to that command. Set `WANDB_PROJECT=shift` and, if needed, `WANDB_ENTITY`. Authenticate before requesting online logging. For example, on the **first** invocation of a given figure snapshot use

```bash
WANDB_PROJECT=shift python -m experiments.boundary utility report "${f[@]}" --wandb online
```

The tracker group starts with `pendulum-boundary-`. Progress, coverage, BC learning curves for new fits, saved-data plots and movies are logged where applicable. Completed stages are never rerun merely to log them. Local records and receipts remain authoritative. If the identical final snapshot was already generated locally, use a fresh figure mode or the explicit saved-report publishing command described below.

```bash
# Explicitly publish the verified LATEST report, including any saved media
WANDB_PROJECT=shift python -m experiments.boundary publish --out "$run" --wandb online
```

This creates a new W&B session each time. It does not refit a policy, run inference, repeat simulations or change the report. Check that `LATEST` points to the desired figure snapshot first.

## 6. Inspect, resume and split

```bash
find "$run" -name FAILED.json -print
python -m experiments.boundary inspect --out "$run" --cells d3c3s3 \
    --start 0 --method lift --horizon 64
python -m experiments.boundary inspect --out "$run" --cells d3c3s3 \
    --start 0 --method lift --horizon 64 --trace | less
# Independent replay of just this master start, all horizons, without altering the main run
python -m experiments.boundary limits methods report --profile full \
    --out runs/boundary-debug-s0 --start 0 --cells d3c3s3 --resume --no-figures
# Resume interrupted anchors, or repeat the exact original command
python -m experiments.boundary methods "${f[@]}" --anchors 0 --cells d3c3s3
```

Replace 0 with the desired start or anchor. Start j belongs to anchor floor(j/8). For a debug study keep `--start` on all subsequent execution and reporting calls. This preserves reference design radius and uses the named start even outside the focus panel. A rerun of an interrupted anchor rebuilds that anchor. A completed shard is verified and skipped. Never delete a receipt to bypass the hash check. For a changed study configuration, code, environment or budget, choose a new root. If history is corrupt, repair or restore the original inputs before relying on reproduction claims.

A single invocation can use several workers. For separate invocations prepare once, then use `--shard 0/4`, `--shard 1/4`, `--shard 2/4` and `--shard 3/4` on otherwise identical commands. This partitions anchor IDs modulo four or scaling task indices modulo four. Do not start duplicate preparation, BC fitting, panel selection or report writers concurrently. Each writer has an exclusive stage lock. Run a final report after all shards finish. The separate `--from-stages` switch controls post-processing only. Filters with several values should come after positional stages.

## 7. Optional additions

The core path is the verified original bank, five physical cells, two metric controls, primary boundary variants, first-direction, margin and path diagnostics, unshifted and shifted direct, local precision checks and analytic mismatch. Include utility to discuss the frozen policy. The following extensions use separate labels or roots.

```bash
python -m experiments.boundary methods report "${f[@]}" --expanded --cells d2.5c2.5s3 d2.5c4s3
python -m experiments.boundary scaling report "${f[@]}" --biased
python -m experiments.boundary limits utility report --profile full --policy-limit 4 \
  --out runs/boundary-p4 --cells d3c4s3 --workers 4 --resume
for seed in 3322 3323 3324 3325; do
  python -m experiments.boundary prepare directions oracle limits methods report \
    --profile full --data-seed "$seed" --out "runs/boundary-$seed" \
    --workers 4 --resume "${primary[@]}"
done
```

The P=4 sensitivity changes deployment only, and the original treatment remains P=3. Compare solver hashes and paired deltas. The seed loop predeclares independent demonstration pools with the same fit seed. Keep them separate from seed 3321 and do not treat different BC fits as independent physical data. No optional learned-model fit or student experiment is scheduled.
