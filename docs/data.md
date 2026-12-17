# Push-T data and branch fidelity

## Protocol and scope

**Simulator provenance.** We use the [local ReCHUNK implementation](../rechunk/pusht/sim.py) for replay, physical teacher checks, handoffs and policy evaluation. The original Diffusion Policy `PushTEnv` class is not invoked. The `public` condition uses recorded v7 demonstrations and the `native` condition uses re-recorded trajectories. Both use the same local simulator. `native_success` refers to its termination rule. Report this distinction in figures' captions, tables and any methods description. The replay audit measures fidelity on the recorded commands. Equivalence to upstream on new policy actions remains untested.

Each policy starts from one demonstrated training episode. The world model sees all designated training episodes. The default counts are \(N_{\mathrm{policy}}=1\) and \(N_{\mathrm{WM}}=165\). Recovery is tested at a known training start. These counts describe the design even in the pretraining audit tables.

The adapter targets the [Diffusion Policy v7 task](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/task/pusht_lowdim.yaml) and [public archive](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip). It reads the stored rigid state, never fits free keypoints. The [upstream collection script](https://github.com/real-stanford/diffusion_policy/blob/main/demo_pusht.py) records the current state and target **before** stepping. It uses the episode number for the reset seed. We treat that mapping as a hypothesis for each export and check the initial pose. The archive digest and extracted episode hashes in `dataset/manifest.json` identify the actual data. Pin the source with a trusted SHA-256 if available. A digest computed on first download detects later changes but does not independently authenticate the publisher.

We implement headless dynamics from the [upstream Push-T environment](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/env/pusht/pusht_env.py). The [upstream environment file](https://github.com/real-stanford/diffusion_policy/blob/main/conda_environment.yaml) used Pymunk 6.2.1. We pin Pymunk 6.4.0 for CPython 3.11 wheels. The [6.2.1 distribution](https://pypi.org/project/pymunk/6.2.1/) and [6.4.0 distribution](https://pypi.org/project/pymunk/6.4.0/) both report Chipmunk 7 revision `0593976ef47fcb3957166bd342f6b2bafe4d0e44`. Replay tests are still required. Shapely 2.0.7 computes intersection of simple T outlines. A single outline avoids a shared-edge geometry issue with two adjacent rectangles. Each manifest includes a hash of the local implementation and the package versions relevant to that step. Reference URLs above document conventions, with no runtime import from upstream.

## Workstation sequence

Use the repository root with its Push-T extra installed. The default stage root is `data/pusht`. Every command below accepts `--root PATH` **after** its action verb. No command trains a network.

1. Choose **one** import command. The first downloads once into `source/pusht.zip`. ZIP imports extract only the selected Zarr arrays to a temporary directory, convert them and retain the compact per-episode NPZ files. The other commands read an existing archive or its extracted directory. Set `ARCHIVE` or `ZARR` to the actual local path for the corresponding option.

```bash
python -m rechunk data prepare --download
```

```bash
python -m rechunk data prepare --source "$ARCHIVE" --sha256 "$(sha256sum "$ARCHIVE" | cut -d' ' -f1)"
```

```bash
python -m rechunk data prepare --source "$ZARR"
```

2. Check the source, hash, original dtypes, contact channel, split IDs and episode count. The import fails on the wrong format, missing state, illegal targets, incomplete arrays or an unexpected count. A data configuration supplied to `prepare --config` freezes its choices for all later stages. Keep a separate root for any changed configuration.

```bash
python -m rechunk data inspect
```

3. Run the prelearning audit. It replays every episode, including validation, without learning. The default condition is `public`.

```bash
python -m rechunk data audit
cat data/pusht/audit/public/summary.json
head -n 8 data/pusht/audit/public/eligibility.csv
```

Read every failure category in the eligibility table. Each episode has `audit/public/traces/ID.json` with diagnostics and `.npz` with full time series. Compare initial poses, angles, branch probes, timing and success. Keep the audit separate from teaching and student outcomes.

4. Freeze the first eligible five if possible. Verify checksums and run the numerical data checks on the workstation. The latter uses `RECHUNK_DATA` if set, otherwise the default root. Without a selected dataset the tests covering recorded episodes skip, so rerun them after selection.

```bash
python -m rechunk data select --count 5
python -m rechunk data verify
python -m pytest -q scientific_checks/test_data.py -rs
```

The selection is immutable. The pilot takes the first ID. If only a smaller pilot is feasible, explicitly select `--count 1` and document the limitation. Up to ten IDs are supported. To change the count, condition or exclusions while reusing the same audit, copy only the checked inputs to a **new empty** root and select there. To remove an inspected development reference, set `DEV_ID` to the integer episode ID first. Choose this ID before evaluating additional students. Development exclusions affect the policy cohort only.

```bash
mkdir data/pusht-confirm
cp -R data/pusht/dataset data/pusht/audit data/pusht-confirm/
python -m rechunk data select --root data/pusht-confirm --count 5 --exclude-development "$DEV_ID"
python -m rechunk data verify --root data/pusht-confirm
```

5. For cluster use transfer `dataset/`, `audit/`, `selection.json` and `SELECTED.json` under the selected root. The source ZIP, images and staging lock stay on the workstation. Run `data verify` on both hosts and compare selection fingerprints. It hashes the entire selected audit and every staged WM episode. Offline planning checks parent manifests only. Data access in scheduled stages rechecks every WM episode and the selected traces. Reissuing an identical interrupted audit resumes at intact, already recorded episode reports. A marker is written only after the stage completes. Retain the original tree on a checksum failure and investigate any dependency, source or code change.

## Explicitly different condition if public replay is unsuitable

With consistent recorded action timing but too few successful, faithful public replays, the operator can record a new **simulator-native** demonstration per candidate using the public target sequence. Run this as a separate protocol, with no existing selection in that root. If a selection already exists, use a fresh root with a copy of `dataset/` as above and specify `--root` throughout.

```bash
python -m rechunk data audit --condition native
cat data/pusht/audit/native/summary.json
python -m rechunk data select --condition native --count 5
python -m rechunk data verify
```

The native condition stores the actual simulated observations, targets, contacts, velocities and terminal step under `audit/native/traces/`. It uses the verified legacy mode if uniquely determined. Otherwise it starts with the fixed seed rule and configured legacy setting, disclosing the discrepancy with the public recording. Only successful reproducible native recordings with enough pre-success windows qualify. The world model always reads the original public split, even for these IDs. No public-reference fidelity claim extends to this condition. If eligibility remains insufficient, report the count. Do not select by label yield or quietly relax the checks.

## Data timeline and reset

- A new split uses NumPy `default_rng(0)`, a permutation over the 206 episode IDs, then 165 training and 41 validation episodes. We have no verified public split matching this export and these counts. There is no mixing across episode boundaries. The selection permutation uses `default_rng(137)` on sorted training IDs, then filters eligibility. All settings are in `configs/data.json`.
- One recorded row has \(o_t=(x_p,y_p,x_T,y_T,\theta_T)\) and applied target \(a_t\). Rigid body position uses the local geometry origin. Units are pixels, radians and seconds. Positive angles follow the physics coordinates. We start in \([-\pi,\pi)\), then add shortest signed frame increments, using the same rule online. The raw angle and zero-based step also remain on disk. Time is reconstructed at 10 Hz. The initial student history repeats the first observation with its pusher position as the neutral target. WM examples and teacher queries require a real prior command.
- For \(T\) public rows, the [collector](https://github.com/real-stanford/diffusion_policy/blob/main/demo_pusht.py#L77-L98) saves the current state and target before the physics step. Only \(T-1\) transitions have a recorded successor. The last target can produce success on replay even when every stored observation has coverage below 0.95. Describe such an episode as a successful replay. The post-action state is available only in the audit. A native recording includes its actual terminal observation.
- `Data.episode` and `Data.reference` expose transition-complete data for dynamics, calibration, teacher validation and handoffs. The original demonstration for policy training needs a history and 16 recorded actions. The separate `policy_demonstration` view checks the public commands against replay and includes the final command whenever it was applied before termination. If either recorded or replayed coverage first reaches 0.95 at observation \(j\), the last allowed command is \(j-1\). This view adds no simulated observations or padding. All base and post-training arms use the same original command windows. Native references already include the final transition.
- A reset uses NumPy `RandomState(seed)` with two pusher draws from integers in \([50,450)\), two object draws in \([100,400)\) and angle \(2\pi z-\pi\) for a standard normal draw. Seed is episode ID plus a fixed offset, zero by default. After placement the world advances by 0.01 s. The audit checks both placement orders against the initial pose alone. Legacy sets position then angle, rotating around the displaced center of gravity. Modern sets angle then position. An ambiguous or unverified order disqualifies a public reference. No pose is pasted at contact.
- The 512 px arena has radius-2 segment walls at coordinates 5 and 506. The kinematic pusher has radius 15. Absolute targets must be in \([0,512]^2\). Each 0.1 s control interval has ten 0.01 s substeps. Acceleration is \(100(a-p)-20v\), applied before each physics step. The world has zero gravity and damping parameter 0. The T consists of local rectangles \([-60,60]\times[0,30]\) and \([-15,15]\times[30,120]\). Its mass is 1, center of gravity \((0,45)\), moment twice the first rectangle's unit-mass moment, matching the upstream convention. The goal pose is \((256,256,\pi/4)\).
- Raw coverage is intersection area divided by goal area. Reward clips coverage divided by 0.95 to the unit interval. The environment's native termination uses a strict \(>0.95\). Study success includes equality. The outer evaluation budget handles truncation. Already successful initial states cannot qualify as handoff candidates.

## Audit rules and frozen phases

The full traces distinguish recorded values from replay, including the number of comparable observations. The independent kinematic pusher recursion starts at rest and tests target timing throughout every episode. A maximum error above 0.001 px blocks selection under both conditions. Inspect the aligned and adjacent-frame discrepancies before attributing a problem to a teacher.

For public eligibility the maximum initial pusher and block errors must each be within 0.001 px and the initial angle within 0.00001 rad. Across all aligned frames the maxima are 0.02 px for the pusher, 1 px for the block, 0.01 rad for angle, 0.01 for absolute coverage discrepancy and 1 px for difference in step lengths of the concatenated pusher and object position vector. Both shortest angle errors and consistency of the online angle branch are checked. The public contact count includes wall collisions. Compare first contact within one step, starting at index 1 since waiting for teleoperation can clear the initial contact counter. If this channel is absent, apply the same pusher-to-rectangle distance test at recorded and simulated nodes and flag the proxy. Use actual simulated pusher-T contacts for phases.

The branch checkpoint consists of the reset record and all applied actions. Reconstruct from reset to the first pusher contact, or midpoint if absent, leaving at least one transition for the probe. Compare with the uninterrupted simulation through up to eight further controls. Histories, velocities, rewards and overlaps must agree within \(10^{-9}\) in native units. Contact events, counts and termination must agree exactly. Every new branch also checks the saved simulator trajectory through the requested start. Pose-only restoration is unavailable by design.

Only training IDs with successful replay, a passed branch probe, at least eight distinct classified source times and at least one valid handoff phase are eligible. Let \(t\ge1\) be the prefix source and \(q=t+4\). Classify on the unperturbed simulator replay, before any learned evaluation. Use complete windows through \(q+16\) for proposals, through \(q+4\) for evaluation. This permits later alignment anchors in evaluation. All handoffs must precede success.

| Phase ID | Event rule |
|---|---|
| `approach` | First pusher contact exists and is later than \(q\) |
| `contact` | First pusher contact lies in \((t,q]\) |
| `push` | All three intervals ending at \(q\) have pusher contact and object displacement over those intervals is at least 0.5 px |
| `rotation` | Absolute unwrapped angle change from \(t\) to \(q\) is at least 0.1 rad |
| `alignment` | Coverage at \(q\) is at least 0.65 |

Each evaluation anchor takes the earlier median source time in its eligible set. A source may represent several phases. The audit saves all overlaps via the complete proposal index lists, plus phase counts and selected anchors. A missing phase stays missing. No substitute anchor, alternate teacher or solver outcome affects these choices.
