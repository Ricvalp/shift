# ReCHUNK phase 1 operator guide

Run these commands yourself at the indicated checkpoints. Start from the checkout containing this guide. A plan never submits work. The project has no default training invocation, tracker or network import. Use a fresh checkout destination and distinct output directories for new protocols.

| Evidence | Machine | Primary artifacts |
|---|---|---|
| Local EERD and predictions | Workstation CPU | `runs/arm`, `results/arm` |
| Planar motion and feasibility | Workstation CPU | `runs/planar`, `results/planar` |
| Public-data fidelity | Workstation | `data/pusht` |
| One reference policy and shared WM | Peano compute jobs | `plans/*.json`, `runs/push/<row_id>` on Peano |
| Diagnostic and recovery reports | Workstation after retrieval | `results/physical`, `results/labels`, `results/pilot` |

The study uses one training demonstration per policy, privileged training dynamics data and known training starts. The intended WM count is 165. Read [study.md](docs/study.md) for hyperparameters, comparisons, protocols and denominators before freezing. Numerical accuracy, plots, data compatibility and cluster readiness require the checks below.

**Optional W&B tracking** covers the world model, base policy, every distinct post-training model and the aggregate reports. Follow [tracking.md](docs/tracking.md) for the dashboard, recovery and sync commands. Tracking is disabled by default. Local scientific artifacts remain the source of truth.

Use the [ICML 2027 figure guide](results/ICML_FIGURES.md) before preparing artwork. Standard `plot` and `aggregate` commands produce previews. Add `--paper` with a fresh output directory to typeset and verify embedded Type 1 fonts. These reporting commands only read saved inputs. Keep each reviewed study in the private `results/final/` archive. Preserve its full run and report, including rejected attempts, code and exact environment. For learned studies retrieve the complete training and evaluation lineage, including checkpoints, optimizer state and raw traces. The compact results-only transfer in section 6 omits those files.

## 1. Workstation setup

Use Bash in `/home/rvalperga/shift`. All later workstation blocks assume this directory and the activated environment. CPython 3.11.11 is the reference runtime. The workstation had `uv` on PATH at implementation. If using a system CPython 3.11 instead, use `python3.11 -m venv .venv` in place of the uv command and record the patch version. Never replace an unrelated environment.

```bash
cd /home/rvalperga/shift
uv venv --python 3.11.11 --seed .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m rechunk doctor
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
python -m rechunk plan --software
```

These commands run in place, so an editable install is optional. The base requirements cover experiment 0. CPU PyTorch is needed for the shared lift, experiment 1 and model checks. The `train`, `pusht` and `test` extras in `pyproject.toml` document the optional dependencies. The separate torch index chooses the intended build. No Push-T simulator is required for 0 or 1. The software plan uses unbound reference slots, prints commands and counts, and has no executable manifest. Confirm that the pilot has 12 tasks. No GPU is used by the normal doctor. A missing dependency or mismatched package version should be corrected before its scientific stage.

### Researcher-only CPU checks

These **do** execute numerical work, including a short synthetic optimizer and restart check. Run them in order. Default pytest discovery is restricted to `tests/`.

```bash
python -m pytest -q scientific_checks/test_arm.py -k 'not enumeration and not kkt'
python -m pytest -q scientific_checks/test_geometry.py
python -m pytest -q scientific_checks/test_arm.py -k 'enumeration or kkt'
python -m pytest -q scientific_checks/test_planar.py
python -m pytest -q scientific_checks/test_learning.py
```

Investigate any failed assertion before interpreting a sweep. The arm checks cover the actual prefix, independent forward endpoint, metric, anchor derivatives and oriented bracket, true Hessian, reflection, enumeration and numerical resolution. Shared solver checks include AD versus central differences, mixed block, horizontal residual, affine example, no-op, convergence, and the independent reduced-arm KKT comparison. The learning suite checks shift, disturbed-action successors, frozen copies, initialization and continuation after interruption. Simulator and recorded-data checks follow selection below.

## 2. Experiment 0 on the workstation

```bash
python -m rechunk reference arm --out runs/arm
python -m rechunk plot runs/arm --out results/arm
cat runs/arm/failures.txt results/arm/checks.txt
cat results/arm/slopes.csv results/arm/limits.csv
```

The main grid is 216 cells and 55,296 directed entries, plus tighter repeats. Inspect `runs/arm/anchor.json`, `diagnostics.csv` and `cells/*.json`. A completed ledger may contain unresolved measurements. Check stationarity, the linear Taylor term, diagonal zeros, symmetry, rank, endpoint and refinement flags. The paper figure is `results/arm/ReCHUNK-two-link-arm.{pdf,png}`. Compare predicted and measured limits in `limits.csv`, reference discrepancies in `references.csv`, numerical issues in `residuals.csv` and raw distances separately in `distances.csv`. The slope fit has a fixed seven-point interval. The extended control has zero quartic prediction. A measured sixth-order signal is a separate observation. No bootstrap applies to exact enumeration. See [arm.md](docs/arm.md).

Optional supplements have independent outputs.

```bash
python -m rechunk reference arm --mode waypoint --out runs/waypoint
python -m rechunk plot runs/waypoint --out results/waypoint
python -m rechunk reference arm --mode scalar --out runs/scalar
python -m rechunk plot runs/scalar --out results/scalar
cat results/waypoint/checks.txt results/scalar/checks.txt
```

Look for `ReCHUNK-waypoint` and `ReCHUNK-scalar` figures and CSV/LaTeX tables in the respective results directories. The predictions use different models. To recover interrupted local stages repeat the original command with `--resume`. Intact arm and planar shards are reused. Completed directories are immutable. A changed config requires a fresh `--out`. All plots read verified saved outputs only.

## 3. Experiment 1 on the workstation

```bash
python -m rechunk reference planar --out runs/planar
python -m rechunk plot runs/planar --out results/planar
cat runs/planar/failures.txt results/planar/feasibility.csv runs/planar/arrivals.csv
python -c 'import json; d=json.load(open("runs/planar/report.json")); print(d["demos"],d["affine"]["passed"])'
```

Expect 56 cases × 4 methods plus the affine comparison. Inspect both demonstration checks, arrival velocities and last forces, route, segment clearances, saturation, endpoint and suffix gates. Passing the endpoint alone does not establish safety. The demonstration, fixed illustrative pulse, lifted family, and arrivals are in `results/planar/ReCHUNK-planar-reaching.{pdf,png}`. Compare direct optimization in `ReCHUNK-planar-direct`. Raw traces and failed attempts remain under `runs/planar`. No student is trained. For a separate convergence run use `python -m rechunk reference planar --strict --out runs/planar-strict`. See [planar.md](docs/planar.md) and [geometry.md](docs/geometry.md).

## 4. Push-T preparation on the workstation

Use the [local headless Push-T implementation](rechunk/pusht/sim.py) throughout this protocol. Record its adapter hash and the data selection fingerprint with the run. The public dataset label describes the demonstration source. See [simulator provenance](docs/data.md#protocol-and-scope).

Install the state-only adapter. Run **one** preparation command. The first downloads the public Diffusion Policy archive once. For an existing file set `ARCHIVE` to its absolute path on this workstation and use the commented alternative instead. A directory containing the v7 Zarr export is also accepted. Use `--sha256` with a trusted source digest if available. The archive is large, so check space before download.

```bash
python -m pip install -r requirements-pusht.txt
python -m pip check
python -m rechunk doctor --push
df -h .
python -m rechunk data prepare --download
# Alternative import
# python -m rechunk data prepare --source "$ARCHIVE"
python -m rechunk data inspect
python -m rechunk data audit
cat data/pusht/audit/public/summary.json
head -n 8 data/pusht/audit/public/eligibility.csv
```

Inspect the archive checksum, v7 export name, command units, the new seed-0 whole-episode split, frame timing, reset verification, dtypes, first contact, pusher/T position and wrapped angle errors, raw coverage and restore probes. The adapter verifies the episode-ID seed hypothesis and both legacy reset orderings. It always reconstructs branches by replay. A timing mismatch blocks selection because it also affects WM supervision. A final recorded action without a recorded successor can complete a policy chunk. It cannot supply a dynamics transition. See [data.md](docs/data.md) for tolerances and phase rules.

Only after inspecting the eligibility ledger, freeze the first five eligible training references in the predeclared order, or use `--count 1` for a pilot-only study. Keep the same five-ID selection for nested expansion.

```bash
python -m rechunk data select --count 5
python -m rechunk data verify
python -m pytest -q scientific_checks/test_data.py scientific_checks/test_learning.py -rs
python -m rechunk plan --profile pilot
```

Check for skipped recorded tests. The selected fingerprints live in `data/pusht/selection.json` and `SELECTED.json`. This workstation plan inspects the design only. Freeze the actual GPU manifest in the Peano environment. Selection is never by teacher performance. When exactly five training references qualify, the first can be a nested pilot for a frozen protocol. Changing scientific settings in response to that pilot leaves only four fresh eligible references for confirmation. Document any change before expansion and keep the development reference separate.

If genuine public replay is unsuitable, first diagnose the failures. A distinct optional protocol re-records the targets from native resets and uses the resulting successful state sequences as new references. Before selection in a fresh root with the same staged dataset, run `python -m rechunk data audit --condition native`, inspect `data/pusht/audit/native/summary.json`, then explicitly use `python -m rechunk data select --condition native --count 5`. Keep the original public WM training split. Never mix reference protocols or use fabricated intermediate resets. If settings change after pilot inspection, exclude the development reference and freeze a new cohort as in [data.md](docs/data.md).

## 5. Stage a dedicated Peano checkout

The supplied quickstart is dated 16 December 2026. Verify all current limits. The alias `peano` belongs to the SSH client, often the laptop. The proposed **unverified** Peano directory is `/hpc/home/phi/rvalperga/rechunk`. Use a new dedicated directory if that path exists for other work. Set `RECHUNK_ROOT` to the same absolute Peano path in the client and login shells. No other project is required.

**SSH client**

```bash
export RECHUNK_ROOT=/hpc/home/phi/rvalperga/rechunk
ssh peano
```

**Peano login node**

```bash
export RECHUNK_ROOT=/hpc/home/phi/rvalperga/rechunk
mkdir -p "$RECHUNK_ROOT/data/pusht"
cd "$RECHUNK_ROOT"
pwd
ls -la
exit
```

**SSH client with the checkout**. If the workstation has the alias, run this from `/home/rvalperga/shift` there. The helper uses rsync with an explicit project source list and separate data transfer, includes untracked source and omits the archive, environments, caches, Git metadata, prior results and logs. It never uses deletion. Always inspect the destination first because rsync updates matching filenames.

```bash
bash hpc/stage_files.sh "peano:${RECHUNK_ROOT:?set the dedicated Peano directory on this client}"
ssh peano
```

**Laptop relay if the workstation lacks the alias**. Use this instead of the preceding transfer. Set `WORK` to the laptop's actual workstation SSH alias or user@host. The laptop mirror is `$HOME/rechunk-relay`. If the laptop cannot reach the workstation, use removable storage for the same source list and data. Avoid copying any virtual environment.

```bash
read -r -p 'Workstation SSH alias or user@host? ' WORK
mkdir -p "$HOME/rechunk-relay"
cd "$HOME/rechunk-relay"
rsync -a -s --exclude='.venv*/' --exclude='__pycache__/' --exclude='.*' \
  --exclude='/data/' --exclude='/runs/' --exclude='/results/' --exclude='/plans/' \
  --exclude='/hpc/logs/' --exclude='/wheelhouse*/' --exclude='prompt.md' \
  "$WORK:/home/rvalperga/shift/" ./
rsync -a -s "$WORK:/home/rvalperga/shift/.python-version" .
mkdir -p data/pusht
rsync -a -s --exclude='source/' --exclude='.*' "$WORK:/home/rvalperga/shift/data/pusht/" data/pusht/
bash hpc/stage_files.sh "peano:${RECHUNK_ROOT:?set the dedicated Peano directory on this client}"
ssh peano
```

**Peano login node**. Use these shell settings after each login. Slurm opens logs before the job script runs. Create the directory from the submission root first.

```bash
module load slurm/slurm/25.05
export RECHUNK_ROOT=/hpc/home/phi/rvalperga/rechunk
cd "$RECHUNK_ROOT"
mkdir -p hpc/logs plans runs/push
sinfo -o '%P %D %l %G'
scontrol show config | grep MaxArraySize
module avail 2>&1 | grep -Ei 'python|cuda' || true
command -v python3.11 || true
command -v uv || true
```

Reported `aiq` had 7–8 NVIDIA B200 per node and `gpuq` had four H200. Both reported 100-hour maxima, subject to tighter account limits. `defq` previously reported zero nodes. Confirm partition, GRES, driver, supported Python and your account limits locally. No account, QoS, CUDA module or CPU partition is assumed. The stage times range from 45 minutes to 24 hours in `configs/resources.json`. Each array task requests one named accelerator. Physical checking itself runs on CPU within the allocation. If policies forbid this, use an approved workstation CPU profile. No heavy training, replay, derivative checks, bootstrap or plotting belongs on the login node.

**Peano environment**. Use an available CPython 3.11 interpreter or load the actual available Python module first. With approved network access and uv you can use the workstation venv creation command instead. Build a fresh environment on Peano. Use the same Python patch version for the optional cross-machine CPU evaluation.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-pusht.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip check
python -m rechunk doctor --push
python -m rechunk data verify
```

Compare the selection fingerprint with the workstation. The [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/) lists the 2.7.1 CPU and cu128 builds. [PyTorch's 2.7 release notes](https://pytorch.org/blog/pytorch-2-7/) describe Blackwell support. Actual driver and hardware compatibility must pass the scheduled test. Do not select a global GPU index.

**Offline alternative**. On a networked Linux x86-64 workstation with matching Python and platform, build wheels for the cluster. Keep this wheelhouse separate from project transfer. For a laptop relay first copy `wheelhouse/` to that client with rsync.

```bash
mkdir -p wheelhouse
python -m pip wheel --wheel-dir wheelhouse -r requirements-pusht.txt
python -m pip wheel --wheel-dir wheelhouse torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
(cd wheelhouse && sha256sum ./*.whl > SHA256SUMS)
```

**SSH client**

```bash
rsync -a -s wheelhouse/ "peano:$RECHUNK_ROOT/wheelhouse/"
```

**Peano login node**, after creating and activating the venv, substitute this for online installation.

```bash
(cd wheelhouse && sha256sum -c SHA256SUMS)
python -m pip install --no-index --find-links=wheelhouse -r requirements-pusht.txt torch==2.7.1
python -m pip check
python -m rechunk doctor --push
python -m rechunk data verify
```

### Optional W&B setup before the pilot

On Peano and on the workstation, use the activated project environment. For a network-restricted Peano install, add `-r requirements-wandb.txt` to the workstation wheel build and the offline installation above. With the wheels already installed, omit the first line below.

```bash
python -m pip install -r requirements-wandb.txt
python -m pip check
python -m rechunk doctor --push --wandb
export WANDB_PROJECT=rechunk
export RECHUNK_WANDB=offline
```

Repeat the exports after each login. This enables offline recording for the submission and aggregation commands below. Where compute-node network access is approved, use `wandb login` and `export RECHUNK_WANDB=online` for live monitoring. Add `--wandb-figures` to the workstation aggregation commands to include the saved physical checks, recovery maps and magnitude curves. See [tracking.md](docs/tracking.md) to sync or recover a run.

## 6. Scheduled GPU check and pilot A

**Peano login node**, from the staged root, with `.venv` active. Submit only one check. The H200 command replaces the B200 line. All sbatch overrides precede the script name.

```bash
mkdir -p hpc/logs
job=$(sbatch --parsable --partition=aiq --gres=gpu:b200:1 hpc/gpu_check.sbatch)
# H200 alternative
# job=$(sbatch --parsable --partition=gpuq --gres=gpu:h200:1 hpc/gpu_check.sbatch)
job=${job%%;*}
echo "$job"
squeue -u "$USER"
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,NodeList
tail -n 40 "hpc/logs/rechunk_gpu_$job.out" "hpc/logs/rechunk_gpu_$job.err"
```

**Scheduled compute job**. The check script runs `srun .venv/bin/python -m rechunk.doctor --push --device cuda:0`. It must report the torch version, CUDA runtime, assigned GPU, visible devices, native architecture support and `CUDA matmul OK`. Wait for a completed zero exit. During pending state logs may not exist. Recheck driver and wheel on any mismatch. The same scheduler-selected index is used for later stages.

**Peano login node**. Set `PART` to the checked partition. The launcher pairs `aiq` with `gpu:b200:1` and `gpuq` with `gpu:h200:1`. The output manifest path is `plans/pilot.json`, with default data at `data/pusht` and outputs under `runs/push`. The plan and freeze commands cannot call sbatch. Freeze writes a manifest only if the path is new or the contents match. Each task records an index, immutable row ID, parents and half-open shard. Freeze includes the separate held-out evaluation schedule. The dry run prints commands for individual stages with parents already complete. Use the submit command for dependent jobs.

```bash
source .venv/bin/activate
PART=aiq
python -m rechunk plan --partition "$PART"
python -m rechunk freeze --partition "$PART"
python -m rechunk status plans/pilot.json
```

Check the pilot settings, requested resources and log directory. The total is **12 tasks in eight submissions**. The first gate uses five singleton tasks. The WM and base train independently. A dependent shared bank draws 64 prefixes per condition. The screen solves the first ten draws per condition plus a shared ten CCIL attempts. The physical job compares direct and lift to unchanged controls at K and B and through the suffix. This initial batch ends there.

The [training schedule](docs/study.md#models-and-schedules) assigns 10,000 world-model and 5,000 base-policy updates to Pilot A. Pilot B adds 2,500 updates per distinct post-trained model. The plan prints totals across models, including up to 52,500 post-training updates in the default pilot. If a budget changes, preview the new plan and freeze it under a fresh filename if the previous manifest already exists.

```bash
python -m rechunk submit plans/pilot.json diagnostic --partition "$PART" --cap 2
squeue -u "$USER"
python -m rechunk status plans/pilot.json --all
```

Each printed job ID is recorded in `hpc/logs/submission-ID.json`. To control every dependency separately, substitute **one at a time** `wm`, `base`, `bank`, `screen`, `physical` for `diagnostic`, waiting for required parents. The standalone command after initial label generation is `python -m rechunk submit plans/pilot.json physical --partition "$PART"`. The scheduler runs all rows via `hpc/stage.sbatch`, which uses the same `python -m rechunk run` as CPU execution. A replaced manifest after queueing causes rejection.

### Monitoring and recovery from interruptions

**Peano login node**. For a single job, set `job` to the numeric job ID printed for the stage. For arrays use the parent array ID. The following example inspects the screen job. For another stage replace `screen` in the filenames with the exact stage name.

```bash
read -r -p 'Slurm job ID? ' job
squeue -u "$USER" -r
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList
tail -n 40 "hpc/logs/rc_screen_$job.out" "hpc/logs/rc_screen_$job.err"
python -m rechunk status plans/pilot.json --all
```

For the labels or evaluation arrays, choose the original zero-based manifest row number. Single-row resubmissions have singleton filenames without the extra index.

```bash
read -r -p 'Slurm array ID? ' job
read -r -p 'Original labels row? ' row
squeue -j "$job" -r
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList
tail -n 40 "hpc/logs/rc_labels_${job}_${row}.out" "hpc/logs/rc_labels_${job}_${row}.err"
cat "hpc/logs/submission-$job.json"
```

- Pending (PD) usually means priority, resources, dependency or limits. Check the reason in squeue. Running (R) indicates an allocation. Do not resubmit active rows. Completed with exit code zero plus a valid `DONE.json` is the success criterion. A scientifically rejected attempt can belong to a completed shard.
- A failed, canceled, timed-out or out-of-memory job lacks a valid completion marker. Check stderr, MaxRSS and the failing row directory for `FAILED.json`. A hard kill may leave only partial files. `status --all` prints checkpoint progress, `progress.json` records the most recent saved step or completed arms, and the trusted `resume.pt` stores optimizer, RNG and sampler state. To inspect the pilot WM checkpoint metadata without loading weights use the following.
  
```bash
wm=$(python -c 'import json; print(json.load(open("plans/pilot.json"))["rows"]["wm"][0]["id"])')
cat "runs/push/$wm/progress.json"
ls -lh "runs/push/$wm/"*.pt
```

- Cancel only after confirming the ID. An unsatisfied `afterok` dependency may need cancellation and a new submission after repairing its parent. The following lines are alternatives. The second cancels one array element.

```bash
# scancel "$job"
# scancel "${job}_${row}"
```

- To increase resources, copy `configs/resources.json` to `plans/retry-resources.json` and adjust the relevant [CPUs, GiB, wall time] triple within the site limits. Supply `--resources plans/retry-resources.json` to the retry. Lower `--cap` for concurrent limits. Shard width or scientific changes require a new frozen manifest. For low MaxArraySize, plan a larger shard width before freezing. Use `--indices` for a subset of original task indices within the site's index range. Job names and row outputs remain stable.
- **Resume** uses verified parent checksums and the original indices. The following commands illustrate a single failed row and the alternative of all pending rows in a stage. Use only after `squeue` confirms no such active work. A resumed group skips completed rows. Change `labels` to the actual stage as needed. For a full manifest append `--full`.

```bash
python -m rechunk status plans/pilot.json
python -m rechunk submit plans/pilot.json labels --indices "$row" --resume --partition "$PART"
# Alternative for all missing or failed label rows
# python -m rechunk submit plans/pilot.json labels --resume --partition "$PART"
```

- Ledger recovery discards only a torn final entry. Completed attempts, including rejections, remain in the journal. Training restarts from the last checkpoint. A changed parent, invalid hash or duplicate entry is a hard failure. Restore the original intact files or quarantine the affected row and its descendants outside the result root before deliberately rerunning. Never fabricate completion markers. `status` checks receipt lineage without rehashing large files. `status plans/pilot.json --verify` checks all payloads and expects the whole campaign complete. Run that check where filesystem use permits, preferably after full local retrieval.

### Retrieve at each gate

**SSH client with this checkout or laptop mirror**, from its root. `RECHUNK_ROOT` still means the Peano directory. This copies JSON results, including the per-model post-training histories, and manifests. It skips weights, restart journals, compressed trajectories, calibration arrays and the separate W&B directory. It never submits jobs or deletes files. Keep this mirror dedicated to the current campaign. Use distinct manifest filenames across protocols.

```bash
bash hpc/results.sh "peano:$RECHUNK_ROOT"
```

**Laptop relay only**, if using the previous laptop arrangement, from the mirror after the preceding command.

```bash
ssh "$WORK" 'mkdir -p /home/rvalperga/shift/plans /home/rvalperga/shift/runs/push'
rsync -a -s plans/ "$WORK:/home/rvalperga/shift/plans/"
rsync -a -s runs/push/ "$WORK:/home/rvalperga/shift/runs/push/"
```

To retrieve raw data for an individual row later, set `id` to its 24-character ID from status. These can be large. For a full archival copy use the same command without the ID suffix on both sides. Avoid mixing a laptop full copy into subsequent results-only transfers.

```bash
read -r -p 'Row ID? ' id
mkdir -p "runs/push/$id"
rsync -a -s "peano:$RECHUNK_ROOT/runs/push/$id/" "runs/push/$id/"
```

**Workstation**, after the first five tasks complete and results are retrieved. These checks verify the compact files against the frozen receipts. On missing or stale rows aggregation refuses to estimate and writes a sibling `*-incomplete.txt`.

```bash
python -m rechunk aggregate plans/pilot.json --through physical --out results/physical
cat results/physical/diagnostic-summary.txt
head -n 12 results/physical/world-model.csv
head -n 8 results/physical/drift.csv
head -n 8 results/physical/teacher-yield.csv
head -n 8 results/physical/physical-benefit.csv
```

Check [diagnostics.md](docs/diagnostics.md). Inspect `solver-screen.csv` for rank, small singular directions, changes in actions and actual simulator improvement together. Read `teacher-reasons.csv` for gate failures, `ccil-coverage.csv` for distinct predecessor support, and `physical-pairs.csv` for all-attempt and common-accepted differences. The predicted-versus-realized plot is `ReCHUNK-physical-check.{pdf,png}`. Check the 4- and 8-step benefits, early terminations, missing endpoints and 16-step suffix. Rejections get unchanged continuation and zero operational improvement. No success threshold authorizes more work. Inspect collapse, model failure, zero acceptance or absent benefit before continuing. Never tune against test simulator outcomes.

**Peano login node**, only when ready for the rest of pilot A. This submits three array tasks covering [10,28), [28,46), [46,64). It leaves the post-training decision to the operator.

```bash
python -m rechunk submit plans/pilot.json labels --partition "$PART" --cap 2
squeue -u "$USER" -r
python -m rechunk status plans/pilot.json
```

**Workstation**, after completion, repeat the results transfer and aggregate all 64 proposals in each condition. The physical subset does not change.

```bash
python -m rechunk aggregate plans/pilot.json --through labels --out results/labels
cat results/labels/diagnostic-summary.txt
head -n 12 results/labels/teacher-reasons.csv
```

## 7. Pilot B and recovery maps

**Peano login node**. The following explicitly launches post-training and dependent evaluation for the pilot. For a manual pause between them, use `post` and later `eval` separately. The post task reuses identical supervision, checkpoints every arm and uses the frozen base parent. The three eval tasks each batch 14 scheduled slots across policies.

```bash
python -m rechunk submit plans/pilot.json pilot-b --partition "$PART" --cap 2
squeue -u "$USER" -r
python -m rechunk status plans/pilot.json --all
```

**Workstation**, after completion and another results-only retrieval.

```bash
python -m rechunk status plans/pilot.json --small
python -m rechunk aggregate plans/pilot.json --out results/pilot
cat results/pilot/diagnostic-summary.txt
head -n 12 results/pilot/arms.csv
head -n 12 results/pilot/recovery.csv
head -n 12 results/pilot/contrasts.csv
```

Open `results/pilot/ReCHUNK-natural-attempt.pdf` and `ReCHUNK-assisted-attempt.pdf`. The corresponding `-paired` figures use the intersection of accepted direct and lift IDs. Every main map has `-controls` and `-magnitude` companions and PNG versions. Read `arms.csv` for zero-yield fallback, distinct examples and exposures, `handoffs.csv` for achieved errors and missing phases, `heatmaps.csv` for counts, `groups.csv` and `group-contrasts.csv` for seed/reference/phase results, and `recovery.csv`, `recovery.tex`, `recovery.json` and `contrasts.csv` for aggregate scores. Interpret the maps as requested command offsets. Natural, nominal and controlled results are separate. Early prefix success contributes to unconditional task success and leaves no conditional recovery observation. Inspect zero-offset scores and possible saturation. Pilot results are preliminary. An empty paired intersection cannot establish a supervision difference. Passing the physical check does not imply a downstream benefit.

## 8. Separate optional expansion

**Peano login node, planning only**. Review the design after the pilot. Use a newly frozen cohort excluding any development reference if the protocol changed. A reduced ladder uses the first of the same selected references over all five seeds before adding more. Source, data, software versions and scientific settings must match for nested reuse. No study expands automatically.

```bash
python -m rechunk plan --profile full --refs 1 --manifest plans/ladder.json --partition "$PART" > plans/ladder.txt
python -m rechunk plan --profile full --partition "$PART" > plans/full.txt
head -n 8 plans/ladder.txt
head -n 8 plans/full.txt
```

| Row type | Pilot | One reference × five seeds | Five references × five seeds |
|---|---:|---:|---:|
| Shared WM | 1 | 5 | 5 |
| Base | 1 | 5 | 25 |
| Bank | 1 | 5 | 25 |
| Initial label screen | 1 | 5 | 25 |
| Physical check | 1 | 5 | 25 |
| Remaining label shards | 3 | 195 | 975 |
| Post-training groups | 1 | 5 | 25 |
| Evaluation shards | 3 | 130 | 650 |
| Total tasks before reuse | 12 | 355 | 1755 |

The full profile uses 40,000 updates per world model, 20,000 per base policy and 10,000 per distinct post-trained model. Across five references and five seeds the plan reports 200,000 world-model updates, 500,000 base updates and up to 5,250,000 post-training updates before deduplication. Each post-training job runs up to 21 models sequentially with the default controls. Check the first full-size job's throughput and checkpoint overhead against the configured 24-hour limit before expanding. Pilot timing uses smaller models and batches.

Eight stage submissions cover each column before retries or partial reuse. The five-by-five design has 25,000 proposals **per condition**, 126,250 teacher attempts including the fixed screen and shared CCIL, 1,250 physical proposal branches before comparison, and 31,375 evaluation slots, including any missing phases. The slot budget is 25 × 5 draws × (1 nominal + 5 phases × (1 natural + 49 controlled)). Up to 22 policies including controls give 690,250 policy rollouts before deduplication. Recheck disk quotas, job caps and time using actual pilot accounting. The model, screen and label costs can be substantial. High-cost options are separate. For example `--equal-count` adds 14 pre-deduplication arms, `--strict` tightens the teacher, and a top-level JSON override containing `{"pulse":"impulse"}` selects the held-out profile. Specify `--override FILE` and a new `--manifest` in both plan and freeze. Other exposed keys include `label_shard`, `eval_shard`, `draws`, `episode_steps` and `added_fraction`. Seeds can be given as `--seeds 1 2 3 4 5`.

**Only after review**, freeze either the ladder or the full manifest. The following full commands are opt-in. The first block writes the manifest without submission. Each subsequent submission is a separate decision and requires `--full`. For the ladder add `--refs 1 --manifest plans/ladder.json` when freezing and use the ladder path throughout.

```bash
python -m rechunk freeze --profile full --partition "$PART" > plans/full-frozen.txt
head -n 8 plans/full-frozen.txt
```

```bash
python -m rechunk submit plans/full.json diagnostic --partition "$PART" --cap 4 --full
```

Retrieve and inspect the physical screen first with the pilot aggregation sequence using `plans/full.json` and a fresh output directory. Only then consider the remaining label jobs.

```bash
python -m rechunk submit plans/full.json labels --partition "$PART" --cap 4 --full
```

Retrieve and inspect the completed label bank before post-training. Wait for successful parents between these two commands.

```bash
python -m rechunk submit plans/full.json post --partition "$PART" --cap 4 --full
# Later, once post-training is complete
# python -m rechunk submit plans/full.json eval --partition "$PART" --cap 4 --full
```

**Workstation**, after complete retrieval.

```bash
python -m rechunk status plans/full.json --small
python -m rechunk aggregate plans/full.json --out results/full
```

Inspect the same artifacts, now with full crossed paired intervals. The 10,000 resamples can take time and should stay off the login node. No results from later experiments are needed.

### Optional local CPU execution

On the workstation freeze a CPU-only pilot with `python -m rechunk freeze --device cpu --manifest plans/cpu.json`. Each stage is explicit, for example `python -m rechunk run plans/cpu.json wm --all`, then replace `wm` in turn with `base`, `bank`, `screen`, `physical`, `labels`, `post`, `eval`, respecting the same gates. Use `--index 0` for a single row, `--resume` after interruption. A CPU label bank or training campaign can be slow.

For local evaluation only, specify `--cpu-eval --manifest plans/hybrid.json` when planning and freezing on Peano. Submit through `post` separately. Retrieve the **complete** row directories for this study including the base and post models. Use the same software versions and source with the CPU torch 2.7.1+cpu wheel on the workstation. Run `python -m rechunk run plans/hybrid.json eval --all` locally. Keep the hardware choice fixed within a matched evaluation. Do not run these commands against results-only copies. The default Peano profile always uses the explicit GPU queue pair.

Stop after phase 1. The repository has no launch path for experiments 3, 4 or an expanded teacher-quality grid.
