# Experiment 0 on the workstation

Commands assume the installation in [the operator guide](../RUN_PHASE1.md). Run from the project root. The reference code needs only NumPy, SciPy and Matplotlib on CPU. The general KKT consistency check also needs CPU PyTorch. There is no random sampling.

## Operator sequence

Run the short scientific checks first. These commands start real calculations and are separate from the software suite.

```bash
python -m pytest -q scientific_checks/test_arm.py -k 'not enumeration and not kkt'
python -m pytest -q scientific_checks/test_arm.py -k enumeration
python -m pytest -q scientific_checks/test_arm.py -k kkt
```

The first command checks the physical identities, derivative signs and scalar regression. The second solves small sets of complete directed tables and tests resolution at the smallest scale. The third compares an independent Torch implementation of the forward plant under the production lift to the reduced lift with identical identity weights and no bounds. Investigate discrepancies before the main calculation.

```bash
python -m rechunk reference arm --mode main --out runs/arm
python -m rechunk plot runs/arm --out results/arm
cat runs/arm/failures.txt results/arm/checks.txt
```

For an interrupted run use the same reference command with `--resume`. Config and code identity must match. Completed arm cells have individual checksums. A failed numerical measurement remains visible in its completed ledger. An incomplete distribution has no EERD. To change tolerances, give the new configuration a separate output directory.

Optional workstation supplements have separate outputs.

```bash
python -m rechunk reference arm --mode waypoint --out runs/waypoint
python -m rechunk plot runs/waypoint --out results/waypoint
python -m rechunk reference arm --mode scalar --out runs/scalar
python -m rechunk plot runs/scalar --out results/scalar
```

## Measurement and prediction

- The two-link calculation uses the nonlinear forward plant on three commands. The six-dimensional history contains two joint positions in unwrapped radian deviations plus the previous dimensionless command, equal to torque times the squared time step. There is no control clipping. Every correction contains four commands. Both terminal positions and the last command return to zero on the regular branch through the anchor.
- `mechanics.py` uses exact inverse dynamics with the velocity term in all three nonzero control slots. The free coordinate is the first position after the query. The embedding uses the factor of √2 on the free position and all three variable commands. Each full stage has weight I₈. To recover the full squared rollout distance, restore the dropped squared history differences with factors 1 and 2. The independent forward simulation checks the endpoint and the distance identity.
- `numerics.py` integrates in the four-dimensional prefix chart. The horizontal velocity uses an analytic fiber Jacobian and a single complex-step directional derivative through the full nonlinear prefix at each evaluation. The waypoint lift carries its fiber coordinate between legs and skips zero-length legs. Both centered lifts are evaluated independently. The direct teacher starts Newton at the first-order formula. Every directed projection starts at the assigned target coordinate and solves against the assigned source embedding, including the direct rows and diagonals.
- `coefficients.py` computes the anchor prediction independently by analytic expansion. In differentiating the fiber Jacobian at zero only the first-order prefix response is needed. The tensors use axis order `(i,j,fiber)` with Ωᵢⱼ = Aⱼᵢ − Aᵢⱼ. The separate numerical test checks the orientation against the bracket of horizontal lifts. Expectations use the unscaled sign distribution. The radial second-order terms of the theorem are distinct from the physical fiber coordinate. No slopes or measured assignments enter the prediction.

## Precision and interpretation

The frozen settings are in `configs/arm.json`. Primary DOP853 uses relative tolerance 3 × 10⁻¹² and absolute tolerance 10⁻¹⁸. All methods, angles and biases at 10⁻⁴ and 10⁻³ are also computed with relative tolerance 6 × 10⁻¹⁴, absolute tolerance 10⁻²⁰, a smaller Newton stopping threshold and ten quadrature nodes. These 24 refinement cells are outside the 216 main cells and 55,296 primary directed entries.

The Newton Hessian contains twice the sum of the Jacobian Gram matrix and the residual-weighted second derivatives. Each accepted solution has positive minimum eigenvalue. The code checks correction sizes in fiber units against multiples of machine epsilon times the local norm scale. A positive gradient norm alone cannot terminate the first iteration. The best evaluated correction must be within 128 machine epsilons on that scale. Roundoff stalls above the requested 12 or 3 machine epsilons are flagged in `solver.at_roundoff`. The actual final gradient and Hessian determine the following diagnostics.

- `excess` uses the five-node integral of the true Hessian along the displacement from the fresh solution, weighted by 1−t. The mapped weights sum to one. `linear_term` is the signed omitted gradient term and `stationarity_energy` is the local quadratic estimate ½gᵀH⁻¹g. Both are saved separately. A value of `resolution_floor` indicates a tiny pair whose excess is comparable to coordinate roundoff. No clipping, absolute-value conversion or plotting floor is applied to an excess.
- `stationarity` warns when the sum of the absolute linear term and local energy estimate exceeds 10⁻⁴ of the pair value above roundoff. These terms are also averaged across all pairs before comparison to 10⁻⁵ of the cell mean. A pair warning can coexist with a resolved cell. Inspect the pair and its weight before interpreting the aggregate. The local energy estimate gives a diagnostic of stationarity without establishing a rigorous error bound.
- `naive` is the direct cost subtraction. Its difference from the integral plus linear term is checked when the integrated excess exceeds 10⁶ machine epsilons times the sum of the two squared costs. At small scales the sixth-order signal can fall far below the reliable subtraction range.
- `higher_quadrature` changes only the quadrature order on the original solutions. `refined_relative` compares a fresh tighter run. The defaults flag relative pair quadrature changes above 10⁻¹¹ and aggregate refinement changes above 10⁻⁵. Check the maximum endpoint norm, the rank of the full 6-by-8 forward derivative at relative cutoff 10⁻¹¹, diagonal zeros, symmetry and centered agreement. The hard endpoint tolerance is 10⁻¹¹. The prior 10⁻¹⁴ residual scale is a diagnostic expectation, separate from that threshold.

## Files and figures

- `runs/arm/summary.json` and `diagnostics.csv` identify every attempted cell. The `cell_id` and optional `refinement_id` locate `cells/<id>.json`. Each ledger preserves query assignments, history and command traces, directed IDs, terminal vectors, singular spectra, Newton traces, integrated and naive excess and timing. IDs enumerate the four signs in lexicographic order starting at all negative. `anchor.json` contains the independent tensors for each elbow.
- `results/arm/ReCHUNK-two-link-arm.pdf` and `.png` use saved data alone. Staggered markers distinguish coincident centered curves. Dotted lines in the lower panels are limits from derivatives. Slope guides indicate powers only. Missing or nonpositive values are flagged and produce gaps.
- The CSV and LaTeX tables `slopes`, `limits`, `references`, `residuals`, `distances` and `reductions` are emitted beside the figure. Slopes use all seven scales in the fixed inclusive interval [10⁻⁴, 10⁻³]. A missing or unresolved point invalidates a fit. `limits.measured` means EERD divided by ε⁴ at 10⁻⁴. Relative errors are signed, equal to measured divided by predicted minus one. Reductions are one minus the ratio to direct. Zero denominators stay blank. `references` checks the prior rounded values with absolute tolerances 1.2 × 10⁻⁶ for six-decimal entries and 1.2 × 10⁻¹⁰ for the two components.
- The extended-arm quartic prediction vanishes by reflection. Reversing the waypoint as well as the perturbation preserves odd symmetry. Smooth first-order agreement gives sixth-order or smaller excess. A fitted slope near six would support a nonzero sixth-order term for these choices only. Inspect `sixth` in `distances.csv`. The deterministic enumeration has no bootstrap interval. EERD and raw rollout distance answer different questions. Neither establishes downstream success.
- `results/waypoint/ReCHUNK-waypoint` overlays the biased bent-arm prediction at nine multipliers. `results/scalar/ReCHUNK-scalar` shows κ=1 with the scalar analytic limits. Each supplement writes PDF, PNG and a corresponding CSV and LaTeX table. The scalar table also retains κ=0, including numerical roundoff. Its solver checks the real stationary roots of its own cubic, including the degenerate linear case. The scalar chart, statistical law and limits are independent of the two-link study.
