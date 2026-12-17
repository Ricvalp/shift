# Experiment 1 on the workstation

This is a deterministic illustration of corrections with a known plant. No student is trained. Follow the [operator guide](../RUN_PHASE1.md) for the CPU environment including PyTorch. From the project root the following commands perform scientific work.

```bash
python -m pytest -q scientific_checks/test_geometry.py scientific_checks/test_planar.py
python -m rechunk reference planar --out runs/planar
cat runs/planar/failures.txt
python -m rechunk plot runs/planar --out results/planar
```

For an interrupted measurement append `--resume` to the identical reference command. Each completed case has a checksum. The optional tighter run below writes a separate artifact and uses the same frozen illustration choices.

```bash
python -m rechunk reference planar --strict --out runs/planar-strict
python -m rechunk plot runs/planar-strict --out results/planar-strict
```

## Design and units

- The forward simulator reconstructs the incoming velocity from two positions. It advances velocity under applied force, linear drag 0.2 and smooth nonlinear drag 0.4, then advances position with the new velocity. Time step is 0.05 s. Both observation slots contain position and static goal in metres. The initial history repeats the start and stores a zero prior force. Physical simulation uses the full command with no hidden resets. The disk is forbidden space with a collision gate, independent of the rollout metric.
- Each reference uses two 76-step minimum-jerk legs through (0, ±0.5) m, followed by eight hold steps. The commanded force is the exact discrete velocity increment divided by the time step plus the two drag terms. Forward replay from rest supplies the histories. Check the prescribed path replay, 3 cm clearance beyond the 0.25 m disk, final error below 3 cm, final speed below 0.05 m/s, route and componentwise force limits ±4. A failed demonstration is recorded and its cases stay in the ledger.
- `configs/planar.json` freezes approach t=28 and turn t=72. The query follows four applied commands. Each route and phase uses the zero offset plus positive and negative axis offsets of 0.25, 0.5 and 1 held for those four steps. Only the proposed prefix is saturated to the legal box. Two extra cases on each route prescribe an identical final prefix position at the turn and opposite offsets of 0.003 m along x at the penultimate sample. Reconstruct the entire prefix and measure its achieved velocity from forward replay. The declared 56 cases give 224 method attempts, including unchanged continuation. A separate unconstrained affine check regenerates the reference with nonlinear drag disabled.
- The [shared geometric solver](geometry.md) uses exact differentiable dynamics, the full two-position endpoint and exact final force. Only redundant goal equations are omitted and both goal copies are checked. Divide positions and goals by `position_scale_m` and both force slots by `force_scale`, each initially one. Each stage diagonal in standardized coordinates is `stage_diagonal_before_dividing_by_B` divided by eight. The default assigns unit weights before division. Learned-model support gates are inapplicable.
- Independent physical validation executes the candidate then the recorded suffix from the computed endpoint. Safety requires legal forces and positive clearance at nodes and along every linear inter-sample segment through the task end. A pass additionally requires the entire terminal history within the standardized tolerance, exact terminal force and a maximum standardized suffix discrepancy through q+16 of 10⁻⁴. This distinguishes physical safety from rejoining the expert. The unchanged row is expected to miss some equalities. Signed vertical-centreline crossings distinguish upper and lower routes. Multiple or missing crossings are ambiguous. Collision is labeled separately.
- At K=4 report progress as the decrease in distance to the goal, the decrease in deviation from the time-aligned reference, position and velocity error, and standardized history error. At B=8 report full history discrepancy. Effort integrates squared force over B, multiplied by 0.05 s, with an additional change effort relative to recorded actions. Every successful lift stores actual prefixes, correction blocks and physical trajectories at s=0, 0.2, …, 1. Here s parametrizes the path between prefixes. Physical time advances separately within each trajectory.

## Inspecting outputs

- `runs/planar/refs.json` contains both references. `report.json` includes the checks, scales, W, counts and the affine direct-versus-lift maximum force discrepancy. Check `affine.passed` and inspect the optimizer records if the difference exceeds 10⁻⁵ or either solve failed. `attempts.csv` includes all methods, with blank physical fields for unavailable candidates. `arrivals.csv` includes achieved positions, velocities, final forces and saturation. Individual `traces/<case>.json` files retain solver diagnostics and all physical samples. Reported failure categories can overlap.
- The four panels in `results/planar/ReCHUNK-planar-reaching.pdf` and `.png` use the upper approach with force offset (0, −0.5) and the upper turn arrivals, chosen in advance. Panel (a) shows both demonstrated routes, the hatched forbidden disk, the goal and a prefix zoom. Panels (b) and (c) share physical limits for unchanged continuation and ReCHUNK. The faint paths show feasible solutions at earlier prefix interpolation parameters s. A count flags missing or rejected intermediate samples. Panel (d) magnifies the two arrival histories in millimetres. Arrow lengths represent velocity multiplied by 0.09 s. The signed labels give measured horizontal velocity in m/s.
- `ReCHUNK-planar-direct.pdf` and `.png` compare direct, fixed metric and rollout lift on identical axes. Both figures are intended to span two columns. Solid correction lines show the first four commands and dashed lines show the next four. The ring marks the desired rejoin, and crosses mark actual endpoints. Short flags indicate failures or ambiguous crossings. See `attempts.csv` for the position errors at B, the full endpoint checks and all simultaneous failure reasons. `feasibility.csv` and `.tex` summarize scheduled, safe and fully passing attempts. Plots read saved data only. No figure substitutes a more favorable case on failure.

## Reading the arrival panel

The dark point in (d) is the arrival position. Open colored circles show the preceding positions. A dotted guide connects the arrival to the velocity arrows, which sit 12 points higher for legibility. This display offset preserves their lengths and directions. The original preview places the arrows directly on the paths. The flag “Route ambiguous” (formerly “Ambiguous”) refers only to the route classification. A path can cross the vertical centerline multiple times while staying clear of the obstacle and satisfying all rejoin conditions.

To use the reviewed measurements with the updated layout, choose a fresh report directory. For submitted artwork see the [figure guide](../results/ICML_FIGURES.md) and add `--paper` with a separate output directory.

```bash
python -m rechunk plot results/final/experiment-1/planar/run --out results/planar-preview
```
