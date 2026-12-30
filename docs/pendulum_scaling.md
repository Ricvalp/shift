# Local consistency and boundary diagnostics (E)

This precision study is independent of recovery rates. It asks how costly a *pair* of assigned labels is compared with solving the second query afresh from the first assigned rollout. The common endpoint is an equality on one unwrapped local branch. There is no learned model, frozen policy, reachability classifier, horizon selection or speed filter.

## Running locally

See [the boundary runbook](pendulum_boundary.md) for the parent study, source verification and independent data seeds. Run from the repository root in the project environment. Each command below is researcher-operated. Keep the chosen profile, input archive, options and source code identical for resume.

```bash
source .venv/bin/activate
python -m pytest -q scientific_checks/test_boundary_scaling.py

# Inspect the task keys and upper counts without executing the study
python -m experiments.boundary fixture panel scaling --profile full --plan

# Independent fixture and eight-direction pilot
python -m experiments.boundary fixture panel scaling report \
    --profile pilot --out runs/boundary-pilot --workers 2 --resume

# Full-precision analytic fixture and dynamics-only window selection
run=runs/boundary-full
python -m experiments.boundary fixture panel \
    --profile full --out "$run" --resume
cat "$run"/scaling/fixture/finite-qp.json
cat "$run"/scaling/panel/selection.json
ls "$run"/scaling/panel/coefficients-*.json

# First selected window at the first radius, including angular refinement
python -m experiments.boundary scaling --profile full --out "$run" \
    --scales w0-j0 --resume
cat "$run"/scaling/w0-j0/scales.csv

# All centered precision jobs, resuming the previous job
python -m experiments.boundary scaling report --profile full --out "$run" \
    --workers 4 --resume

# Optional shifted-circle diagnostic, with the same panel and additional keys
python -m experiments.boundary scaling report --profile full --out "$run" \
    --workers 4 --biased --resume
cat "$run/$(cat "$run/LATEST")"/scaling.md
```

To restrict work, append `--scales w1-j0 w1-j3` or `--shard 0/4` (then 1/4 through 3/4). Use `--biased --scales w1-j3-biased` for one off-center cell. The scheduling unit is one window, law and scale at both precisions, with all methods and angular resolutions together. A failed stage resumes by repeating that unit. Use a fresh output directory to rerun an already committed measurement. Keep the full input settings, run `panel` there and use `--scales` for the one key. For a table-only snapshot run `report` with `--no-figures`. Use `--paper` after installing the [paper export tools](../results/ICML_FIGURES.md).

## E1 and E2

The affine fixture is implemented in [local_fixture.py](../experiments/boundary/local_fixture.py). The full grid spans ε = 2⁻⁴ through 2⁻¹⁶, with 32- and 64-point probability-normalized product Gauss–Legendre rules for the continuous symmetric law. The pilot uses exponents 4, 10 and 16 and orders 8 and 16. Both include the two and three atomic laws and an eight-node asymmetric check. The design support comes from the actual intervals. The positive-shift example on [−2,−1] has separate feasibility fields for the origin and the displaced labels.

The numerical route differentiates the affine embedding with respect to the two fiber coordinates. It integrates horizontal motion by RK4 at 4 and 16 steps. For fresh projections it solves the affine KKT systems over all four active sets, including the unconstrained candidate. The one-sided assignment enforces the tangent condition on the positive ray. The paired zero-excess assignment constructs the negative-atom label by projecting the positive contact. The scalar reference uses 42 and 82 decimal digits, with quadrature roots and weights refined at each precision. It evaluates the full difference of the two squared distances to each vertex, in factored form. This avoids subtracting two costs dominated by their order-ε² horizontal terms. The higher-precision result supplies the reported fixture coefficient. Unavailable assignments have no EERD. The numerical arrays still expose the inadmissible attempt for inspection.

The finite-design QP whitens by the transpose of the Cholesky factor of M, eliminates the weighted gauge with an orthonormal null basis of the probability row and solves bounded linear least squares by BVLS. All components of v are free and only the normal multipliers have lower bounds. The row sets contain *all* maximizing atoms of each signed response. With strict inward reserve, a unique maximizer per row and independent active radial gradients, `interpretation=sharp`. Ties or dependent rows give a lower bound under the local smooth hypotheses. Without the inward condition or with a failed residual check, the result is unavailable. The problem is an asymptotic comparator, separate from a teacher.

For three atoms the fitted v values select the second-order radial offsets relative to the maximizing atom. The gauge at that atom is set by contact. A second assignment uses the independent rational offsets in the addendum. The limiting predictions in the figures and the QP estimate are independent of measured EERD. The continuous unshifted trajectory can be inadmissible. Two-atom paired excess is predicted to be exactly zero and receives no logarithmic slope.

## E3 panel and predictions

Selection considers every D = C = S = 3 master anchor with B in {8,16,32,64}. The endpoint derivative must have rank two, conditioned whitened singular spectrum at most 10⁶, a numerically verified strict inward direction or no active commands, and ρ_lin > 10⁻¹⁰. Among eligible candidates choose the lowest condition number, then highest capacity, then lowest horizon and anchor index. The slots are fixed before measuring labels.

| Key | Rule |
|---|---|
| w0 | At least two active commands, B in {8,16,32} |
| w1 | B = 64, preferring at least two active commands |
| w2 | No active commands |
| w3 | B = 64, largest active count among multiply active eligible windows |
| w4 | No inward direction, largest active count, retained as an ineligible diagnostic |

Ties and missing slots are visible in `selection.json`. A duplicate of an earlier slot points to the original. No replacement is chosen after seeing any derivative comparison, fit or outcome. The pilot evaluates w0 at j = 0,1. The full run uses j = 0 through 7 for every distinct eligible window. A missing slot gets an explicit unavailable record.

Let m be (0,0) or optionally (0.5,0). Use scaled input offsets εX with X = m + (cos θ, sin θ) and ε = min(0.5τ, 0.2ρ_lin) 2⁻ʲ / (1 + ‖m‖). The design always covers the continuous circle analytically. Measurement uses equal weights at θ = 0.317 + 2πk/n. The pilot uses n = 8. The full run uses n = 16 throughout and n = 32 at j = 0,3,7. No speed-based redraws occur. Compare `nominal_envelope` and `fresh_envelope` to the attempted counts and check the historical redraw fields independently.

[local_derivatives.py](../experiments/boundary/local_derivatives.py) computes simultaneous first and second derivatives of the held-torque RK4 map. Initial directions and endpoint residuals are scaled by (1,√9.81), actions are physical and the action feature divides by 3. Every pre-action feature has weight 1/B. Write G = DΨᵀDΨ, J = DᵤF, H = [I;L] and Λ for the equality multipliers. Differentiate the two rows

\[
 G_{U,:}H + J^\top\Lambda=0,\qquad DF\,H=0
\]

along both horizontal and every vertical direction. The left-hand KKT matrix is the same at each differentiation. Its derivatives contribute to the right-hand side. With Euclidean-orthonormal N spanning the physical null space of J, form M = NᵀG_UU N and P = HᵀGH. The bracket is the difference of the two cross derivatives of L, expressed in the N basis after checking tangency. The S tensor is the solution with M and the directional derivatives of P along (0,Nᵢ). Independent central differences use normalized displacements 0.002 and 0.001 with unbounded Newton restoration on the same endpoint fiber. These out-of-box derivative evaluations never count as physical labels.

Population predictions integrate the bracket and symmetric tensor polynomials by an equally spaced octagon, exact through angular harmonic four in each variable. The centered coefficient combines squared M norms of Ω/2 and S/4. The straight biased path adds half the expected squared norm of Ω(m,X−m). The waypoint path has the centered prediction. Expected leading deformation is trace(P)/2 + mᵀPm + dᵀG_UU d. A separate finite-octagon QP uses W = Ω/2 − S/4 for panels with at most ten active rows to limit the dense solve. Its optimum has no role in selecting references.

## Measurement and precision

Each precision setting has a single repaired shift shared across angles and angular resolutions, also across straight and waypoint paths for the noncentered law. The nonlinear repair error, first-order displacement discrepancy, minimum slack and auxiliary ε^(3/2) term are recorded separately. Original smooth lift, constrained continuation and bounded direct projection have independent availability.

[local_fresh.py](../experiments/boundary/local_fresh.py) starts each fresh optimization with the source commands at the target query. Batched unbounded Gauss–Newton projection checks KKT residuals and an independent reduced-Hessian test with discrete adjoints for the curvature terms. The unbounded optimum can stand in for the constrained local solution only with strictly positive slack beyond numerical uncertainty. Other pairs require bounded sequential QPs, checking equality, dual feasibility, complementarity, stationarity and positivity of the Lagrangian Hessian on the equality tangent. This is a conservative local test. There is no global optimality certificate. The self-projection is the same label with exactly zero excess. For non-self pairs the signed full squared gap uses a compensated dot product of z_f − z_Y with (z_X − z_Y) + (z_X − z_f). One missing assignment or fresh solution makes the full EERD unavailable. No mass is redistributed.

Inspect precision *before* reading slopes. Each solver pass has its own tolerance metadata. The tight pass halves the step ceiling and quarters the endpoint, action and integration tolerances **after** applying the coarse floors. These floors are 2 × 10⁻¹³ for the endpoint, 8 × 10⁻¹³ for the action step and 10⁻¹¹ for both integration and step doubling. The two passes thus retain distinct stopping tests even at very small radii. A fine tolerance too large relative to ε² triggers a precision warning. The ceiling is 0.001 ε² for endpoint and action steps and 0.1 ε² for integration error controls, with solver units converted to physical torque. The smooth check includes both relative and absolute terms.

Noise flags also cover missing coarse results, nonpositive means, significant negative gaps, differences or uncertainty larger than max(10⁻⁶, 2% of the normalized coefficient), normalized control differences above 0.1 and endpoint, normal-coordinate or projection-step errors above 0.001 ε². The fresh cost diagnostic estimates the contribution from endpoint multipliers, remaining stationarity, numerical contact with a bound and roundoff. A bound counted as active can retain small nonzero slack. Include twice the sum of absolute products of its multipliers and slacks because the SQP objective is half the reported squared cost. These terms give a sensitivity estimate. Very small radii may be numerically unresolved. A failed independent coefficient audit or |C*| < 10⁻¹⁰ suppresses shared-path slope interpretation. Check absolute differences and the angular refinement table as well. In E1 the decimal and RK4 precision comparisons use a 10⁻⁶ absolute threshold on the normalized coefficients.

## Local file dictionary, schema 1

Each task directory under `scaling/` has a transaction receipt and `scales.csv`, `scales.json`. The latter records elapsed time, resource and call counters. The panel retains `population.csv`, `selection.json` and `coefficients-<slot>.json` with tensors, residuals, finite-design comparator and both population predictions. The fixture retains `support.json`, `finite-qp.json` and pair arrays. Each local radius job adds `references.json`, `traces/<method>-<n>.json.gz` and `pairs/<method>-<n>.npz`.

| Field | Meaning |
|---|---|
| `raw`, `trace`, `task` | Relative paths within the named task, resolved from the run root under `scaling/` |
| `n`, `pairs`, `pairs_ok`, `unavailable_mass` | Number of atoms or quadrature nodes, ordered pair count, successful pair count, original missing probability |
| `available`, `reason`, `noise` | Complete law measured, failure summary, precision warning |
| `eps`, `relative_half_tau`, `j` | Local scale, fraction of original 0.5τ and refinement index |
| `eerd`, `power`, `coefficient`, `target` | Signed mean excess, scaling exponent, normalized value and independent prediction |
| `deformation`, `deformation_target` | Mean squared rollout change from the original expert divided by ε² and its prediction |
| `negative`, `min_raw`, `beyond_noise` | Signed negative count, minimum observed gap, E3 negatives beyond estimated numerical uncertainty |
| `refinement`, `precision_delta`, `cost_per_eps4` | Absolute normalized solver discrepancy, E1 digit-refinement discrepancy, E3 cost uncertainty divided by ε⁴ |
| `tolerance_floors`, `precision_limited` | Active coarse floors and flag for inadequate fine resolution relative to ε² |
| `box_uncertainty`, `box_per_eps4` | E3 full-square complementarity sensitivity, raw and divided by ε⁴. The pair archive also stores each ordered pair's raw term. |
| `path_slack`, `fresh_slack`, `normal_error` | Worst checked path slack, minimum fresh clearance and linearized normal error in torque coordinates |

The NPZ pair indices are [source,target]. `weights` includes self-pairs. The fixture saves radial labels, unconstrained and constrained vertices, numerical and decimal gaps. E3 saves scaled directions `X`, physical `labels_x`, assigned controls `labels_u`, embeddings `labels_psi`, result masks and failure reasons, fresh `actions`, `slack`, normalized errors, curvature and signed `excess`. The `free_` prefix marks unconstrained solves and `coarse_` denotes the first precision pass. NaN marks missing numeric data. Always consult the masks. Load with `allow_pickle=False`.

The report exports `scaling.csv`, `scaling-repair.csv` (one shared reference per radius, adjacent-scale orders of the nonlinear repair with the inward buffer excluded), `scaling-panel.csv`, `scaling-unavailable.csv`, `scaling-costs.csv`, `scaling-refinement.csv`, `scaling-slopes.csv`, `scaling.md` and E1/E3 PDF and PNG sheets. Slope windows are contiguous two- and four-point log fits. Dotted lines show analytic predictions. Crosses mark precision warnings. Missing points stay blank. Captions should name the law, horizon, quadrature order, precision limits and any method overlap.
