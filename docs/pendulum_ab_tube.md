# Experiment B3 · PATCH with endpoint tolerance

Compare `tube` to B1's torque-constrained PATCH on the same starts, horizons,
frozen models and assigned targets. B3 permits the endpoint to lie anywhere
in the task's scaled Euclidean tolerance ball. The bank fixes the radius
$\varepsilon$ before the solve. The speed envelope and independent ordinary
and refined physical tests still apply. The physical goal is always the
recorded endpoint.

## Geometry

Let $v=U/3$ and $x_s=x^E+s(q-x^E)$. The scaled endpoint residual is

\[
r(s,v)=T^{-1}\big(F(x_s,3v)-F(x^E,U^E)\big)-s b,\qquad
T=\mathrm{diag}(1,\sqrt{9.81}).
\]

Here $F$ is the frozen model's terminal state. For a replay target $b=0$.
For a recorded target $b$ is the scaled difference from the anchor replay to
the recorded endpoint, wrapping the angular difference once to $[-\pi,\pi]$.
The solver stays in this winding. Since $\varepsilon<\pi$, the Euclidean
distance for a feasible local endpoint agrees with its wrapped distance.
The implementation uses the same floating-point anchor convention as B1.

Let $\Psi$ stack scaled pre-action states and normalized torques, divided by
$\sqrt B$. At each step of size $h$ the predictor solves

\[
\min_d \tfrac12\|\Psi_v d+h\Psi_s\|_2^2
\quad \text{subject to}\quad
\|r+r_vd+hr_s\|_2\le\varepsilon,\quad |3(v+d)|\le C .
\]

This retains the mixed gradient $h\Psi_v^\top\Psi_s$ and the drift term
$-b$ in $r_s$. Starting at this predictor, local Gauss–Newton iterations
minimize $\tfrac12\|\Psi(s+h,w)-\Psi(s,v)\|_2^2$ subject to the nonlinear
endpoint ball at $s+h$ and the same box. Each iteration recomputes the model
trajectory and its Jacobians.

## Numerical checks

On a proposed torque face, whitening the positive-definite metric reduces
the linearized ball projection to a scalar nonnegative multiplier solve.
For free-column whitened endpoint Jacobian $W=U\Sigma V^\top$, the updated
residual has components $(U^\top e)_i/(1+\lambda\sigma_i^2)$ and keeps the
entire orthogonal component of the face minimizer's residual $e$. A small
inward margin of at most $\min(10^{-10},10^{-8}\varepsilon)$ guards replay
roundoff. All acceptance tests use the original radius. SLSQP may suggest
a face. Its proposed commands are never used directly.

The solver checks the box, endpoint norm, stationarity and complementarity.
Each bound can enter or leave at every step. The controller compares a full
step against two half steps and retains the half steps on acceptance. The
checks apply at accepted knots. They do not certify every intermediate
real value of $s$. B3 inherits B1's full Jacobian rank checks, repair
budgets, error control and retry limits. Both cap the inner stationarity
and complementarity residuals at $5\times10^{-10}$ in the study profile.
The reduced face calculations differ. B1 applies a rank threshold to the
reduced equality Jacobian. B3 retains every positive singular value in
the norm constraint and requires a finite dual certificate.
A failed local solve is recorded as a rejection. It does not prove global
infeasibility. No equality solve or shooting restart fills a failed label.

Use the shared model and physical replay errors for comparisons. The native
B3 endpoint diagnostic uses the Euclidean norm. The hard solver's native
diagnostic uses a maximum norm.

## Researcher-run verification

```bash
python -m pytest -q scientific_checks/test_pendulum_ab_tube.py
```
