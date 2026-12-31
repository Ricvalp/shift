# Reading Experiment A

A asks whether a frozen pendulum world model predicts the consequences of
changing a start or a torque sequence. It never searches for a correction.
Each model sees exactly the same controls. The smooth models trained in B2
receive the same diagnostic.

Open `diagnostics.md` and `motion.html` in a completed analysis cell.
`summary.csv` contains mean, median, 95th percentile and the number of
defined observations for each metric at each horizon. The full profile
uses eight training demonstrations, 50 anchors and eight perturbations
per anchor. These are descriptive measurements on the training bank.
Overlapping windows and multiple perturbations of an anchor share data.
For a separate generalization check, `validation.csv` repeats the 1A
validation protocol on the two held-out demonstrations. It reports
open-loop state errors and action Jacobian errors on sampled windows.
The `held-out` clip shows the first 150 actions of the first validation episode.

## Which trajectories enter the comparison?

| Rows in the full profile per horizon | Count | Initial state | Applied torques |
|---|---:|---|---|
| expert | 50 | Demonstration | Demonstration |
| perturbed | 400 | Perturbed | Demonstration |
| perturbed_paired | 279 | Perturbed | Demonstration |
| corrected | 279 | Same perturbed starts as perturbed_paired | Archived constrained PATCH correction |

The 279 corrections come from the original exact-dynamics study at
D = C = S = 3 and B = 64. Each passed its archived physical and refined
replays. Their selection precedes all learned-model measurements.
Use **perturbed_paired** when comparing against **corrected**. These rows
are the subset of `perturbed` with `paired=True` in `diagnostics.csv`.
`expert` occurs once per anchor. The check profile uses the first anchor.

Readouts at steps 1, 2, 4, 8, 16 and 32 are prefixes of those same
64 actions. Only the final endpoint was targeted by the correction.
An unavailable model prediction or nonfinite derivative stops the cell
so that a numerical failure cannot silently change the sample.

## What do the files measure?

### Forecasts and derivatives in `diagnostics.csv`

Errors use the same normalized endpoint distance as physical recovery.
Wrap the angular difference to the shortest arc, divide velocity by
the square root of 9.81, then take the Euclidean norm. `endpoint_error`
compares an open-loop model forecast to the exact simulator at the same
start and commands. `error_over_epsilon` divides by the recovery tolerance.
`theta_error` and `theta_error_unwrapped` give absolute angular errors in
radians, the second retaining any extra turns. `omega_error` is absolute
angular velocity error in rad/s. `one_step_rms` resets the model to the
true state before predicting each next state in the prefix.

All derivatives use scaled states and torque divided by three. With
$S=\mathrm{diag}(1,\sqrt{9.81})$ and physical local partials $A_t,B_t$,
the scaled partials are $S^{-1} A_t S$ and $3 S^{-1} B_t$.
No derivative of a controller or torque clamp enters these measurements.

| Metric prefix | What is compared |
|---|---|
| `local_state`, `local_action` | Stacks of one-step partials evaluated at identical physical states and torques |
| `forced_state_jac`, `forced_action_jac` | Products of those same local partials propagated causally along the physical path |
| `state_jac`, `action_jac` | Derivatives of each system's own open-loop endpoint with respect to the initial state and the applied prefix |

The forced chain isolates accumulated local derivative mismatch. A further
change in the free chain can reflect the model visiting different states.
These errors are nonlinear and need not add.

The suffixes `_true`, `_wm` and `_error` give norms of the reference,
prediction and difference, respectively. Matrix and stack norms are
Frobenius norms. `_relative` divides the absolute error by the true norm.
`_cos` gives signed alignment of flattened entries except for singular
vector overlaps. A denominator norm at or below $10^{-12}$ leaves a blank
value, and each metric reports its own defined count.

`strong` and `weak` are ordered singular modes of the scaled free
endpoint action Jacobian. Compare their singular values and absolute
left and right vector cosines. Vector signs are arbitrary. A separate
test applies both Jacobians to the **same true right singular vector**.
`effect_cos` measures signed alignment of the two predicted changes.
`effect_gain` divides the model response norm by the true singular value.
The weak mode is absent for one action. A vector requires separation
from zero and other singular values by more than
$\max(10^{-12},10^{-6}\sigma_1)$ in the corresponding spectrum.
Both spectra must resolve the vector for overlap, only the true one
for the shared-input response test.

### Paired changes in `responses.csv`

- **perturbation** changes the start while retaining the expert controls.
  Differentiate at the expert start along the scaled start displacement.
- **correction** replaces the expert controls by the exact correction
  from the same perturbed start. Differentiate at the original expert
  controls along the scaled change in the applied prefix.

The `directional` columns compare the resulting Jacobian-vector products.
Products use the actual displacement including its magnitude and remain
in the tangent space. The `finite` columns compare the endpoint changes
obtained by applying the entire displacement. Finite angular changes
and their differences use shortest arcs. A finite cosine can change
sharply near opposite angles where the shortest direction switches.
The theta and omega components here are in **normalized** coordinates.

`true_nonlinearity` and `wm_nonlinearity` measure the distance between
each linear prediction and the corresponding finite effect, wrapping
the angular discrepancy. Large true nonlinearity means even an accurate
local derivative can be a poor predictor of a full corrective change.

### Recognition in `recognition.csv`

At step 64, would each physically verified correction pass the model
check? `recorded` targets the demonstration endpoint. `replay` targets
the model's own prediction of the unperturbed demonstration endpoint.
Both checks require the corrected model trajectory to stay inside the
archived speed envelope and finish within the same tolerance. The
`benefit` columns subtract corrected endpoint distance from unchanged
endpoint distance at the same perturbed start. Positive values mean an
improvement. The `true` columns always use the physical recorded target.

These counts measure recognition among known physical successes.
Experiment B separately measures what the solver can find and how often
a model-accepted candidate actually works.

## Motion and W&B

Clips use the first eligible archived start ID per perturbation radius.
For the first such start there are also matched expert and perturbed
forecasts. If the check subset has no reference corrections, those two
forecasts use the first available start. Each clip compares `Predicted`
with `Realized` from identical inputs. The other tracks provide context.
`clips.json` records the choices. With W&B enabled, inspect `motion/`
and `frames/` for the clips and `diagnostics/` for selected means and
defined counts. The local CSVs contain the full measurements.
