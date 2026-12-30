# Independent physical reachability for the pendulum

The [audit](../experiments/boundary/oracle.py) consumes just a physical initial state, a target, a horizon, the permitted peak torque, endpoint tolerance, speed envelope and numerical settings. It works offline. No teacher proposals, optimizer states, BC weights or learned-model derivatives enter its searches. Only after generation can a report join the results to the teacher attempts. A path audit passes the particular intermediate source and moving target as another physical reachability problem. That comparison concerns the prescribed physical path. It cannot certify what a learned model can reach.

## Reading an audit

Each status is one of `witness`, `excluded`, `unresolved` and `unsupported`. There are three different events.

| Field | Event | What a witness verifies |
|---|---|---|
| `equality` | Specified unwrapped terminal pair | Original RK4 replay within the saved `equality_tol`, normally $10^{-8}$ in scaled Euclidean distance |
| `tolerance` | Endpoint within $\eta$ with wrapped angular error | Original RK4 replay, any winding, with the supplied physical torque bound |
| `full` | Tolerance plus refined integration and speed checks | Identical actions, ordinary and refined RK45 replay, both endpoints within $\eta$ and both speed traces within the envelope including initial and final samples |

The equality question in real arithmetic asks for zero terminal residual. Numerical equality witnesses approximate it. The exclusion test also allows the numerical equality radius. This prevents a threshold discrepancy in witness comparisons. Solver acceptance, first model-valid restart and utility are separate teacher fields. A failed optimizer or a failed refined replay gives no exclusion. A single trajectory failing the speed test leaves other trajectories possible, except where the required start or all admissible terminal speeds violate the envelope. A witness on another winding can qualify for wrapped tolerance while the requested equality remains excluded.

All exclusions here carry `evidence=numerical`. The discrete strip criterion below is analytic. Implementation uses binary64 arithmetic, a residual check and conservative numerical allowances. A formal directed-rounding certificate would need bounds on all floating-point operations including the trigonometric library. This implementation makes no such claim. The fields `borderline`, `budget_limited`, `failure` and the per-winding `branches` expose uncertainty. Check any contradiction before interpreting a table. Keep the affected inputs and compare the same cap, target representative, tolerance, speed and replay event.

## Why the ordered strips apply

The physical map uses $g=9.81$ and holds a single torque over two classical 10 ms RK4 substeps. Tests compare it to independently written RK stages. Use scaled coordinates $z=(\theta,\omega/\sqrt g)$, dimensionless time step $d=0.01\sqrt g$ and $\lambda=e^d-1<0.032$. The derivative of the dimensionless vector field in $z$ is

\[
A(z)=\begin{bmatrix}0&1\\-\cos\theta&0\end{bmatrix},
\qquad \|A\|_2\le1,\qquad A e_2=e_1.
\]

The forcing derivative is $e_2/g$. Write $P$ and $b$ for the state and torque Jacobians of one substep. The four explicit stage recursions bound the order-$j$ contributions to $P-I$ by $d^j/j!$ for $j=1,\ldots,4$. For $Pe_2-e_2$ the first-order term is exactly $de_1$. For $g b$ the first two terms are $d e_2+d^2e_1/2$, and the remaining terms obey the same bounds. Hence

\[
 \|P-I\|\le\lambda,\qquad
 \|Pe_2-e_2-de_1\|\le\lambda-d,\qquad
 \|g b/d-e_2-(d/2)e_1\|\le d^2/6+d^3/24.
\]

Each $P$ preserves orientation by continuity along $I+t(P-I)$. Measure direction clockwise from $e_2$. A new $b$ has angle in $(0.015,0.017)$ radians, $Pe_2$ has angle above $0.030$, and one step changes the direction of any vector by at most $\arcsin\lambda<0.033$. The angle map of $P$ is increasing. Every propagated old column thus stays ahead of each newly injected one, and their angles stay in $(0,\pi)$ for up to **64 substeps**. The two columns of a held command add. Consequently, for $n\le32$ commands, every angular derivative $A_i$ is positive, and $\det(F_i,F_j)>0$ for $i<j$, where $F=(A,W)$ gives terminal unwrapped angle and scaled speed and $F_i=\partial_{u_i}F$.

To run backward, let $S_0$ be the state derivative of the entire forward suffix being inverted. For chronological command $i$ the inverse column is $-S_0^{-1}F_i$. Its angle component is $\det(S_0 e_2,F_i)/\det S_0>0$ by the same ordering. Ordered minors remain positive. These arguments depend on the held torque, integrator and segment length. They are used for each 32-command half separately. No cone-order argument is applied over 64 commands or to a fitted network.

## From ordered derivatives to exact sections

For fixed angle $a$, increase a later $u_j$ while decreasing an earlier $u_i$ just enough to retain $a$. The speed derivative is $\det(F_i,F_j)/A_i>0$. Therefore a minimum cannot have an earlier unsaturated upper bound and a later command above the lower bound. A maximum satisfies the reverse condition. Compactness gives both extrema. Their controls, indexed in physical time even for inverse integration, have the form

\[
 L_i(t)=-C+2C\,\operatorname{clip}(t-i,0,1),\qquad R_i(t)=L_{n-1-i}(t),\quad 0\le t\le n.
\]

The minimum uses $L$ and the maximum uses $R$. Each boundary has a strictly increasing angle for $C>0$. They coincide at $t=0,n$. Starting from integer knot values, a bracketed solve using bisection and safeguarded secant proposals inverts each angular coordinate. The stored edge brackets expand across knots until the angular uncertainty is covered. To see that no speeds are omitted, interpolate the two controls and repair the angle along a line toward all $+C$ or all $-C$. Monotonicity gives a unique repair, varying continuously and tending to zero as the uncorrected angle approaches $a$ in the interior. The endpoints of the angle domain already have singleton fibers. The intermediate value theorem now gives every speed between the extrema. A sign bracket on the interpolation parameter suffices even when speed varies nonmonotonically. Every prospective witness is replayed with the original plant.

For a strict interior target the image of the action tangent cone at any feasible control spans all first-order endpoint velocities. Otherwise a supporting covector places all admissible generator rays in one closed half-plane. Its product with the ordered columns changes sign at most once and vanishes on at most one column. The necessary bound pattern is one of the two boundary fills, contradicting interiority. The independent `tangent` check measures the largest angular gap of the physical image rays at the returned interior witness. The gap must be strictly below $\pi$. A strict interior intersection at 64 commands implies that some solution has reserve by continuity when slightly shrinking the box. It does not imply anything about the expert's particular tangent cone.

## Numerical enclosures and the split horizon

The inverse of each 10 ms substep $H$ uses the iteration $x\gets y-(H(x,u)-x)$. Its contraction constant is at most $\lambda$, so an observed residual $r$ bounds inverse error by $r/(1-\lambda)$ before roundoff. Inverse integration reverses both substeps and all commands. Applying negative-time RK4 would change the map. A length-$n$ inverse has Lipschitz bound $K_n=(1-\lambda)^{-2n}$. A safe bound for a held torque column is $2\lambda K_n/g$ in either direction. On each fill segment the resulting Lipschitz bound is $4C\lambda K_n/g$.

The [strip engine](../experiments/boundary/oracle_strip.py) checks inverse residuals against $3\cdot10^{-14}$ in scaled norm, rejects unresolved angular ordering, and compares scalar RK4 with the physical step at the forward strip endpoints. Its numerical padding propagates the per-substep residual allowance and a rounding allowance of 128 machine epsilons times a state and action scale, using the full horizon amplification for every step. The scale includes a bound on state growth from $|\dot\omega|\le g+C$. A failed inverse or scalar solve remains unresolved.

- For $B=1$ the original [6,001-point Lipschitz grid](pendulum_model.md#one-step-reachability) uses the explicit $C$. Its statistic stays separate from a supplementary monotone angle inversion. At $C=0$ replay the unique all-zero action sequence directly.
- For $2\le B\le32$, enumerate angular representatives whose padded domains can meet the target and always inspect the requested winding. If the center is outside the strip, the closest point lies on a boundary. For a parameter interval of width $h$ with endpoint distances $d_0,d_1$, a lower bound is $(d_0+d_1-Lh)/2$ before numerical padding, by summing the two Lipschitz inequalities. Intersect this test with the angular lower bound. A priority queue refines the smallest lower bound over **both** curves. All knots are included. A missed central angle alone cannot exclude tolerance.
- For $B=64$ use forward and inverse strips of 32 commands each. At a common angle $a$, the gap is $G=\min(W_f^+,W_b^+)-\max(W_f^-,W_b^-)$. A nonnegative gap allows construction of two controls at a common speed. Concatenate them in chronological order and replay all 64 steps. To exclude, subdivide the angular domain adaptively. Invert both ends of each angular interval using outward numerical brackets on $t$, and enclose each boundary speed by its parameter midpoint value plus or minus its Lipschitz radius and numerical error. Discard only intervals with separated enclosures. Translate inverse domains by $2\pi k$ to cover other windings.
- For radius $r$ expand the backward angular domain by $K_n r$. Test a forward angle interval $I$ against **all** backward angles in its expansion by that amount and pad the resulting speeds by the same amount. An overlap of expanded enclosures never proves reachability. If the global padding already covers a sampled pair, try concatenation. Without a verified witness the search may return unresolved. Tangencies and exhausted budgets can also remain unresolved. The default budget allows 256 subdivisions per winding and search. An optional short split checks the construction at smaller horizons.
- `margin` brackets minimum peak torque for the requested winding only, independently of the speed envelope. It requires an excluded lower cap and verified upper cap for bisection. The zero-cap witness is a separate case. Above-range status retains only a lower bound. A trial with unknown status cannot move either bracket. For a tested cap $C$ and bracket $[l,h]$ report margin in $[C-h,C-l]$ with a missing side wherever a bound is unavailable.

## Stored diagnostics and checks

`witnesses` contains physical torques in chronological order, unwrapped and wrapped errors, peak torque and speed, representative winding and refined validation metrics when evaluated. `branches` stores the searched representatives, brackets, gap bounds or reasons and subdivision counts. `work` separates physical replays, refined replays, ordered-curve evaluations, inverse work and tangent checks. Repeated inverse queries share a bounded process-local cache keyed by the exact target, cap and half length. The maximum measured inverse residual includes cached work. `strip_data` is sampled solely for display. In the exported phase-plane diagram the left panel shows physical paths, query and recorded target. The right panel shows the physical strip boundaries and each motion at the indicated step, halfway through a 64-command path. Curves use the unwrapped branch in the saved data.

From the repository root, run the isolated algebra and mock checks with

```bash
python -m pytest -q tests/test_boundary_oracle.py
```

The researcher-run numerical checks exercise the substep, derivative, inverse, chronological control ordering, cone ordering, split, winding, tolerance, speed and margin behavior.

```bash
python -m pytest -q scientific_checks/test_boundary_oracle.py
```
