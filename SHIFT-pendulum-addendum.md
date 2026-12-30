# SHIFT | Pendulum addendum for Codex

Extend the existing experiment 1A in `Ricvalp/shift`. The project still uses the Python package `rechunk`. Implement this addendum in the user's checkout, alongside the original protocol. Maintain the published method and all legacy defaults. Saturation-aware transport is an optional pendulum study. Leave pushing, Push-T, the two-link study and the manuscript alone.

**Implement only. Do not execute experimental workloads.** The researcher will run them. Do not generate the reference bank, simulate the pendulum, train or load models for inference, start pilots, collect paper measurements, submit jobs, log into Peano or send W&B data. Do not launch the historical sweep. You may inspect existing files and receipts read-only, run static checks, check a genuinely side-effect-free plan and run isolated unit tests on synthetic algebra and mocks. Write the simulator, integration, recovery, scaling and reproduction checks for the researcher to run. Keep every experimental invocation opt-in. End with copyable instructions, including how to inspect a failure and how to resume, and distinguish implemented checks from executed checks.

## 1. Questions, sequence and scope

Deliver all stages, with individual switches, an inexpensive pilot and separately launchable full runs. Prioritize numerical correctness, paired comparisons, reusable evidence and small changes to shared code. If runtime is a concern, provide resumable subsets and cost previews. Do not silently drop a horizon or change a tolerance.

| Stage | What the researcher learns | Default execution |
|---|---|---|
| A. Provenance and reproduction | What changed between the two reported runs? | Workstation, read-only audit first |
| B. Independent reachability | Which endpoints can the physical pendulum reach? | Workstation CPU, independent of teacher |
| C. Command limits | How much does actuator capacity help on the same starts? Does collecting demonstrations with reserve help at fixed capacity? | Workstation CPU |
| D. Boundary methods | At fixed limits, can transport recover more feasible queries? | Workstation CPU, resumable by anchor |
| E. Local consistency | Do the predicted coefficients, failure modes and first-order costs appear? | Workstation, separate precision profile |
| F. Model error | Does any gain survive model mismatch? | Workstation for analytic mismatch. Existing GPU workflow only for optional fits |

Stages A–E are the priority. Implement the small controlled mismatch test too. Do not turn this into another 61-condition sweep. Pendulum student retraining and new robot tasks are out of scope. Use a frozen BC only for downstream utility. The main coverage and reachability analyses must also work without fitting BC. In that case skip the downstream branches and leave utility fields missing.

## 2. Inspect the local state before coding

Read repository instructions, `docs/recovery.md`, `docs/pendulum_model.md`, `docs/geometry.md`, `RUN_PHASE1.md`, the recovery and geometry modules, and local result metadata if present. The following observations came from a default-branch review. The researcher's checkout may include newer cap overrides or uncommitted changes. Preserve them and record discrepancies.

- `rechunk/recovery/pendulum.py` defines the expert, data and RK4 map. `_advance` holds one physical torque over **two** classical RK4 substeps of 0.01 s. Derivatives propagate through both. The state is unwrapped angle and angular velocity. Gravity is 9.81. Stored demonstration actions are cast to float32 before integration. Keep that convention for matching historical data.
- `rechunk/recovery/cli.py` defines profiles, cell dispatch and receipts. `swing.py` builds `cases`, calls shooting and transport, audits proposals and reduces multiple horizons. `transport.py` defines the Markov adapter, metric, shift in the target, validation and the direct SLSQP baseline. `rechunk/geometry/continuation.py` checks predictors, intermediate stages and repairs. Preserve the legacy path for other tasks.
- Inspect `diagnostics.py`, `artifacts.py`, fitting, tracking, live playback and the study's tests. Use the project's planning, stage hashes, locks, deterministic multiprocessing and reporting conventions. Avoid mutable global limits and implicit changes to old result directories.
- In the reviewed implementation `ACTION_LIMIT` and `dyn.limit` affect several distinct operations. Audit every caller including one-step checks, policy output clipping, replay, BC normalization, shooting restarts, derivative units, synthetic disturbed actions, learned-model preprocessing, and motion plots. Do not infer the meaning of a reported “±4” from a file name.
- The researcher reported **46.75% → 71.25%** for ReCHUNK. The earlier note describes 2,023 torque rejections out of 2,400 multi-step attempts and 209 bounded-solver recoveries among those. These are provenance targets, never fixtures for an algorithm to match. Do not tune against them. If historical outputs are unavailable, label the proposed rerun a reconstruction.

Add a read-only comparison of supplied run directories. Read one stable snapshot of receipts, plans, base dataset fingerprints, settings, `bank.json`, candidates, `attempts.csv` and `coverage.csv` where available. Ignore in-progress or unverified shards with explicit reasons. Report missing provenance as unknown. Compare the actual arrays and matched keys as well as configs. Check which reported quantity was measured, whether one-step cases were included, and whether the same starts switched status. If the denominator is 400 and the metric is the published recovered-start fraction, the rates imply 187 and 285, a net change of 98. There can be both gains and losses. Never assume these counts were measured on matched cases.

## 3. Separate the limits and freeze the comparison

Expose four independent, serialized parameters in physical units.

| Symbol | Function | Clean default |
|---|---|---|
| D | Expert limit during collection, including any noisy collection after noise injection | 3 |
| C | Hard correction limit in solving, eligibility and execution of corrective commands | 3 |
| S | Fixed physical action scale in the rollout metric and fixed-action baseline | 3 |
| P | Frozen BC output limit for the continuation after a corrective block and the BC-only comparison | 3, subject to physical limits |

For exact comparisons with D=3 keep the same reference data, BC, preprocessing, query bank, target trajectory, envelopes and post-handoff policy across C. If C<P physically cap BC at min(C,P) on both sides and flag the utility comparison. In a ±4 study permit up to ±4 for actual corrective execution and audits. Do not clip back to 3 downstream. Never describe a ±4 correction as legal in the ±3 plant. If a hardware limit and an algorithm limit are distinct in local work, record both.

Keep action variables in physical units or fixed numerical coordinates, for instance u/3 with bounds ±C/3. Changing S in the metric-only control should leave numerical coordinates and physical tolerances unchanged. If using a variable solver scale, transform the Jacobian, objective, KKT, repair, tolerances and diagnostics consistently and cross-check for scale dependence. For the primary metric use

\[
 \Psi_S(x,U)=B^{-1/2}\operatorname{stack}_{k=0}^{B-1}
             (\theta_k,\omega_k/\sqrt{9.81},u_k/S).
\]

The terminal state is constrained. Preserve the local unwrapped angle for derivatives and the original angular convention for evaluation. In a world-model mismatch cell keep 9.81 as the evaluation and metric scale. Do not silently normalize by the wrong model gravity.

### Master bank

Use the full 1A settings for the definitive paired experiment. Preserve the selected original master bank whenever its provenance is available. Reference defaults are data seed 3321, eight clean training and two validation episodes, 500 frames, 50 anchor indices chosen with room for B=64, four radii (0.5, 1, 2, 4) times the original D=3 spacing τ, two seeded directions, hence 400 starts. The horizons are 1, 2, 4, 8, 16, 32, 64. There are 2,400 multi-step pairs and 2,800 total pairs per full single-proposal method. Use K=4 and the original handoff definition. Verify counts against local overrides.

Freeze the largest horizon, episode identities, anchor and time indices, normalized displacement vectors after redraw, τ, threshold η_eval=0.1τ, speed envelope, target winding conventions, and fit/collection seeds before subsetting. Key by stable episode ID, time, radius, direction, redraw and bank ID. Make pilots deterministic subsets of this bank, with at least one saturated and one slack anchor if available. Include short and long horizons and a B=64 split check. A quicker legacy pilot may have its own different bank. Never pool them.

For D=2.5 regenerate complete feedback demonstrations from the **same resets**, feeding back the resulting state at every step. Clipping a previously recorded sequence offline is invalid. Fit its own BC for the secondary utility experiment. Compare collection regimes primarily at equal C=3 on matched reset IDs, physical times and the original physical perturbation offsets relative to the new anchors. Targets, trajectories and perturbed starts can change. Mark any speed-envelope conflicts explicitly, retain all denominators and add a common-eligible sensitivity table. Do not redraw offsets to improve a result. Report clean expert upright occupancy, capture time, hold, saturations, velocities and trajectory changes. Include approach/swing versus stabilized phase strata using predeclared state/time criteria. A secondary native-protocol table may recompute τ and envelope for each D, always separate. Differences across D measure a data-collection intervention with changed trajectories. Within-D cap changes identify the direct effect of headroom.

### Minimum cells and comparisons

| D | C | S | Purpose |
|---:|---:|---:|---|
| 3 | 3 | 3 | Frozen baseline |
| 3 | 4 | 3 | Capacity alone, same bank and weights |
| 3 | 3 | 4 | Metric change alone |
| 3 | 4 | 4 | Interaction and coupled-normalization control |
| 2.5 | 3 | 3 | Leave 0.5 of reserve at the original physical cap |
| 2.5 | 2.5 | 3 | Same conservative demonstrations, no guaranteed reserve |
| 2.5 | 4 | 3 | Complete the two-by-two D in {2.5,3} by C in {3,4} design |

If the historical ±4 run regenerated D=4 demonstrations, reproduce that exact configuration in its own historical cell. Preserve the frozen D=3 comparison regardless. Implement separate controls for changing the deployment BC cap if it also changed. For the metric crossover it suffices to run the ordinary lift and direct projection, reusing identical physics and baseline results. Cache by complete semantics, not just C or directory. The clean C=3 and C=4 paired comparison is the priority.


## 4. Independent reachability in the actual simulator

This is an offline audit. Give it its own module, independent of all teacher optimizers and of teacher outputs. Reuse the physical step to prevent drift, and independently verify that step in tests. No oracle information may seed, filter or tune a teacher proposal. Cache and join results after generation. Allow an oracle-only run before policy training.

### Three notions of feasibility

1. **Exact endpoint at fixed winding.** The torque box and the float64 RK4 map interpreted in real arithmetic, with the specified unwrapped terminal pair. This is the equality-based teacher's mathematical target. Store the numerical equality tolerance separately.
2. **Endpoint tolerance.** The actual wrapped angular and scaled velocity error ball of radius η_eval. Consider every relevant angular representative. A fixed-winding equality miss alone never excludes this relaxed target.
3. **Full audit.** A legal command sequence reaching tolerance in both ordinary RK4 and the existing refined `solve_ivp` replay, satisfying the original speed envelope at the same sample points in both. The endpoint test relaxes the speed and refined checks. A numerical witness for the full audit must pass both. Use the same candidate in both integrators. Independent of these three notions, track whether the solver was run, whether its own tighter acceptance test passed and whether its candidate helped the frozen BC.

Use separate fields for every notion. At minimum return `witness`, `excluded`, `unresolved`, `unsupported` and evidence. Distinguish an analytic criterion, an interval-certified exclusion and a conservative floating-point estimate. With no justified outward rounding/error bound, tag only numerical exclusions, never formal certificates. A failed optimizer or a missed grid point cannot provide an exclusion. Count borderline and budget-limited cases. Save brackets, tolerances, work, witness actions, winding and validation metrics. For the one-step case preserve the existing Lipschitz grid test with C passed explicitly.

### B in {2,4,8,16,32}

For a fixed query define F(U)=(A(U),W(U)) as unwrapped terminal angle and scaled angular speed. At each of these horizons, A increases with each command and det(F_i,F_j)>0 for i<j, where F_i are the command columns. See the discrete checks below. At fixed attainable angle a the attainable speeds form a closed interval.

For n commands, 0-based i, and t in [0,n] define two fill sequences

\[
 L_i(t)=-C+2C\,\mathrm{clip}(t-i,0,1),\qquad R_i(t)=L_{n-1-i}(t).
\]

Compute the minimum and maximum angles at all −C and all +C. For each covered angle a, bisect the monotone terminal angle on L and R separately. The earliest-first L gives the lower speed. The latest-first R gives the upper speed. Check that they agree at the ends. Preserve brackets near the knots and handle C=0 by direct replay.

The exchange argument is short. If i<j, u_i can decrease and u_j can increase, then at fixed A the derivative of W in u_j is det(F_i,F_j)/A_i>0. Thus the extremizers have the indicated ordered patterns. To produce an interior witness, interpolate the two boundary controls. Restore the angle by moving the interpolant toward all +C or all −C as needed, using scalar bisection. The repaired curve is continuous. Find the desired speed with a sign bracket on the interpolation parameter. Monotonicity of that last curve is unnecessary. Always verify by forward replay. The existence of one interior witness does not imply it meets the speed envelope.

For a tolerance ball, enumerate windings whose enlarged angle intervals can meet the attainable interval. If the center is outside the reachable region the nearest point lies on one of the two continuous boundary curves. Bound distance along both t curves by branch and bound with conservative integration and Lipschitz errors. Include endpoints and knots. Obtain a numerical upper bound from any tested candidate. A positive gap at one central angle cannot rule out a neighboring acceptable angle.

### B=64 is required

A single-switch envelope over all 64 commands is unjustified. Use two 32-command halves. At command 32 intersect

- the forward strip from the initial state, and
- the backward strip from a representative of the terminal target under the inverse of the *implemented discrete map*.

Represent both strips by their angle domain and lower/upper scaled velocity functions. The backward control vector is indexed in chronological order, although inverse integration applies the last command first. Undo each 0.01 s substep separately. For the substep H(z,u) solve H(z,u)=y via `z_next = y - (H(z,u)-z)` or a safeguarded Newton solve. Negative-time RK4 is not its inverse. Check inverse residuals and propagate their error. The same fill searches hold for the backward strip.

At each common middle angle a, compute

\[
 G(a)=\min(W_f^+(a),W_b^+(a))-\max(W_f^-(a),W_b^-(a)).
\]

An exact intersection exists iff the common domain is nonempty and its maximum G is nonnegative. Find a verified overlap or exclude the entire domain with bounds. Use adaptive interval subdivision, not a local scalar optimizer or a fixed mesh. For an angle interval invert each monotone boundary angle at both ends, keeping outward brackets on t. Enclose boundary speeds on these t intervals, e.g. by midpoint plus the derivative bound below and numerical-error allowances. Prune separated intervals. Treat tangencies that cannot be resolved as unresolved. Recover midpoint controls on both halves by the preceding interpolation and angle repair, concatenate in forward time and replay the whole candidate. Cache repeated backward queries and boundary knots by target and cap. A witness for a different winding is separate from success on the intended branch.

For tolerance exclusions a sufficient conservative test is to enlarge the backward strip by K_inv η_eval in scaled Euclidean coordinates, where K_inv is given below. Enlarge both the angle domain and the speed range. When testing a forward angle interval I, bound backward speeds over the backward domain intersected with I expanded by the padded radius, then pad those speeds too. If inconclusive, subdivide the terminal tolerance domain with smaller local paddings, search for a witness, or return unresolved. For enumerating windings one can use the backward domain at the principal representative translated by 2πk due to periodicity. Never claim that a padded overlap proves reachability.

### Why these searches apply to the two-substep RK4

Include a short verification in the repository documentation. Normalize z=(θ,ω/√g), d=0.01√g and λ=exp(d)−1<0.032 at g=9.81. The normalized RK4 stage Jacobians have norm at most one in dimensionless time. If P is the substep state derivative and b the physical torque derivative, the four stage formulas give

\[
 \|P-I\|\le\lambda,\quad
 \|Pe_2-e_2-de_1\|\le\lambda-d,\quad
 \|gb/d-e_2-(d/2)e_1\|\le d^2/6+d^3/24.
\]

Thus det P>0. Measured clockwise from the positive speed axis, a new b has angle between .015 and .017 radians, Pe₂ has angle above .030 and each substep changes any direction by less than .033. The increasing angle map sends every previously positive angle above the angle of a new b while all propagated columns remain below π over 64 **substeps**. This proves positive angle sensitivities and ordered minors. The two propagated columns for a held torque add, preserving these inequalities. In the full discretization these angle bounds are used only through 32 commands in each direction. With S₀ the suffix state derivative and F_i the suffix forward torque column, the inverse-map column is −S₀⁻¹ F_i. Its angle component equals det(S₀e₂,F_i)/det S₀>0 by the same ordering, and the ordered minors stay positive.

The inverse fixed-point contraction factor is at most λ. A single residual bounds its state error by residual/(1−λ), plus numerical error. K_inv=(1−λ)^(−64) bounds the 32-command inverse Lipschitz norm. A conservative derivative norm per held torque in either half is 2λ K_inv/g. Each fill curve varies only one torque at a time, giving Lipschitz constant 2C times that bound. Use higher precision or directed enclosures wherever necessary. Recheck all assumptions before enabling a different discretization. Do not apply this physics result to the learned MLP.

### Output and use of the oracle

- Estimate the minimum peak torque ρ* for the equality target by bisection in C, using nested boxes. A verified feasible upper and infeasible lower bracket are essential. Never move a bracket using an unresolved point. If above the tested range, report the lower bound. Keep equality margin C−ρ*, envelope feasibility and model prediction distinct. Allow a focused margin subset if the B=64 brackets are costly.
- At B≤32 and fixed winding only, an interior target permits every first-order endpoint velocity at every bounded solution. Check this as a consistency diagnostic. At B=64 a strictly interior strip overlap proves that some solution has reserve. It says nothing about the particular expert's tangent cone.
- On failed continuation, independently check the final and failed intermediate source/target pair, including the actual moving target in a learned test if comparing to true physics. Such a check never proves infeasibility inside a learned model. A verified unreachable intermediate state diagnoses a prescribed-path obstruction when the final state is feasible. A few feasible path samples give no global path guarantee. Distinguish local incompatibility at one chunk, solver breakdown, path obstruction, final infeasibility and unresolved status.
- For each C, method and horizon, join witnesses and exclusions to all attempts. Separately count any contradiction between a verified witness and an exclusion of the identical event. Stop that table on contradiction and retain inputs. Include a lower/upper bound on the recoverable fraction when unresolved, and counts by failure mode. Use only matched definitions to call a failure a false rejection.


## 5. Boundary methods on identical starts

Compare the legacy unchanged continuation, shooting, bounded direct rollout projection, fixed-action lift and ordinary rollout lift first. Preserve restart ordering, budgets, KKT tests and rejection logs. Do not select a shooting restart with the true audit. Then implement three named optional variants.

1. Constrained transport from the original anchor.
2. Shared interior reference followed by the **unmodified** horizontal lift.
3. Shared interior reference with explicitly tagged constrained continuation when necessary. For the combined variant first try the shifted smooth lift. On a bounds-related failure, restart constrained transport from the same reference. If the reference is unavailable, run constrained transport from the original anchor and mark that branch. Keep other smooth failures visible. Record all decisions and count the full cost. Keep the two individual variants independently evaluable.

Run the new variants at D=C=S=3, D=3/C=4/S=3 and D=2.5/C=3/S=3 first. Offer expanded cells separately. Match any direct comparator to the same physical endpoint, action cap and metric. Also include the direct projection from the same shared interior reference on a focused subset. This isolates the reference change from the transport rule. Bounded shooting is an independent baseline, never an automatic success attributed to SHIFT.

### First-direction diagnostics

Use physical actions and scaled query offsets x=(δθ,δω/√9.81). At each expert window compute terminal Jacobian J, mixed and action metric blocks and the unconstrained horizontal response L to both scaled basis vectors. In particular with scaled terminal derivative A and mixed block N solve

\[
 \begin{bmatrix}G_{UU}&J^\top\\J&0\end{bmatrix}
 \begin{bmatrix}L\\ \Lambda\end{bmatrix}=\begin{bmatrix}-N\\-A\end{bmatrix}.
\]

Use the existing checked rank-aware linear algebra. Include the action-to-solver chain rule exactly once. In the exact experiment no target drift remains except rounding. For a moving target include its velocity in the constraint.

Log the active set I, signs σ_i, slack distribution, Jacobian rank and condition, free-column rank, and the original outward demand. Use explicit scale-aware tolerances, a near-boundary/undetermined band and a tighter-tolerance sensitivity. Use both of the following diagnostics.

- Per direction, can any v meet Jv=−Ax with σ_i v_i≤0 for i in I? Solve a feasibility problem or minimize the residual over this cone. Verify numerically. A tangent solution gives no guarantee at the final radius.
- Per anchor, maximize γ with Jn=0, ‖n‖∞≤1 and σ_i n_i≤−γ on I. Record solver residuals, numerical margin, and an independent two-dimensional column cone or polar check. Strictly positive γ indicates a common inward direction. No active rows means unrestricted. Two free independent columns suffice but are not necessary.

Reproduce the preliminary initial-direction audit as an inexpensive extra. For a=u/C add features √(λ/B) a_i⁵/5 to the **base rollout embedding**. Test λ in {0,9,99,999}, always with D=C=S=3. Check its induced torque weight 1+λa⁸. Include the fixed metric. The side-chat reference values are 816 attempts with active expert controls, 744 initially blocked by the original lift, 729/708/684 at positive λ, 487 with no admissible tangent. B=64 was reported as 114 ordinary first-direction blocks and zero tangent impossibilities. These figures require independent reproduction. Count multistep pairs, not saturation entries. Report initial-direction and completed recovery separately. A full metric sweep, barrier coordinates and Finsler variants are unnecessary.

### Constrained transport

At accepted (s,U), use endpoint residual E(s,U), rollout Ψ(s,U) and predictor step h. Solve

\[
 \min_\Delta \tfrac12\|\Psi_U\Delta+h\Psi_s\|^2,\qquad
 E_U\Delta=-E-h E_s,\qquad -C-U\le\Delta\le C-U.
\]

Use the actual remaining margins, not post-hoc clipping. Warm-start a local bounded nonlinear projection at s+h minimizing distance to the **last accepted rollout**, with endpoint equality and torque box. Keep endpoint repair within bounds. A predictor-only clip is not a solution. Release active bounds according to inward motion and multiplier tests, handle simultaneous entry/exit, and recompute derivatives when contact changes. Verify scaled primal residuals, complementarity and stationarity. Preserve all reasons on infeasible, ill-conditioned or failed solves. Compare one step with two half-steps, refine on poor agreement or excessive repair, cap retries and report step-size sensitivity. The existing smooth integrator may serve regular intervals. Record bound contacts, releases and nonlinear repairs separately. No fourth-order optimality claim for this solver.

### Shared displacement

For each common reference group use one anchor, horizon, model, cap, target, perturbation law and scale. The full operational bank mixes four radii. Use **one** displacement per group across all radii for the main practical study. Report a secondary per-radius version only as a strategy conditioned on known magnitude. Do not compute a new reference independently for each direction.

For the centered local study x=εX with X on the full scaled unit circle. Use h_i=‖L_i‖₂ for active rows. For an ellipsoid with shape Σ, use √(L_i Σ L_iᵀ). For a finite design-only set take the maximum signed demand on that set. Avoid using held-out perturbations to choose the reference. For a two-leg path through a mean waypoint include the path origin, using max(0,h_i) for a vertical-first construction. Support bounds for directions are in scaled input space. The application-specific threshold η_eval is distinct from ε.

Solve once per group in physical torque coordinates

\[
 \min_d \tfrac12 d^\top G_{UU}d,\qquad Jd=0,\qquad
                  \sigma_i d_i\le-h_i\quad(i\in I).
\]

For asymptotic tests use provisional expert U^E+εd+ε^(3/2)n with a fixed normalized strictly inward n. Restore the exact nominal model endpoint on the same local branch using a bounded nonlinear repair. Verify the repair is O(ε²) and preserves sufficient slack. Do not require the auxiliary ε^(3/2) term to be O(ε²). With a noncentered law and h_i<0 the labels-only QP can permit an outward shift at zero. Use the path-safe right-hand side −max(0,h_i) in the actual vertical-first solver. With no active constraints use the original anchor in this local test. For the displaced method start every horizontal lift in the group from this same repaired chunk and retain the original demonstration for BC. Report deviations relative to the original expert. Keep the target equal to the original one even if the new anchor has a small numerical residual.

**Finite radii need a separate design.** For actual support radius R, first estimate capacity using a linear program

\[
 \max_{\Delta\in\mathbb R^B,\,\rho\ge0}\rho,\quad J\Delta=0,\quad
          |U_i^E+\Delta_i|+\rho\,\|L_i\|_2\le C\quad\text{for all }i.
\]

Here Δ is free in sign and only ρ is nonnegative. Report ρ_lin/R and whether the support fits, including nearly saturated inactive commands. This is a linearized common-reference diagnostic. A failure says nothing decisive about individual nonlinear queries. The earlier reconstruction reported inward feasibility on 0, 1, 3, 6, 9 and 17 of 17 active windows as B increased from 2 to 64 by doubling. Tabulate the previously reported 4 of 17 B=64 saturated anchors covering 0.5τ as a check, never a selection rule.

Implement the following finite-radius variant. Skip the shift if the original reference covers the requested support with a buffer. Otherwise use a fixed, declared fraction of the available linearized radius, e.g. R_design=min(R,0.9ρ_lin), and solve the minimum-cost displacement with all command bounds tightened by R_design‖L_i‖₂. Provide a small numerical safety margin where feasible. Repair on the original endpoint fiber. Recompute L and actual reserve after repair. If necessary use a fixed backtracking schedule on the **design radius** and a trust limit on nominal rollout displacement. Log every proposal and the final supported fraction. A parameter such as 0.9 is an engineering choice, separate from the asymptotic QP. Keep the full original evaluation queries even when the design radius is smaller. A zero capacity, no inward direction or nonlinear failure must remain visible. Show pure variant coverage including unavailable references and a separate deployable fallback result. Never present the eligible subset alone. Count reference computation once and amortize over actual labels per group.

Save the nominal motion change, target error, speed trace, before/after slack, QP feasibility and dual diagnostics. Add a zero-perturbation check for expert fidelity. A shared shift can assign a different control sequence to the same expert state, which matters if mixing with the original BC data.


## 6. Local consistency and boundary diagnostics

Keep these small, independent of the 400-start performance table. They concern exact endpoint matching and label consistency. A large empirical recovery threshold does not verify the theorem.

For each ordered iid pair X,Y compute **full squared** excess

\[
 e(X,Y)=\|\Psi_X-\Psi_Y\|^2-
              \min_{V\in\mathcal F_Y^{\rm adm}}\|\Psi_X-\Psi(Y,V)\|^2 .
\]

The fresh optimization starts from source rollout Ψ_X and uses the target query Y, the common endpoint and the same box. Compare on the local equality branch. Include self-pairs with zero excess and correct product weights. Never divide the squared objective by two. Keep all assigned labels and all fresh projections feasible. Report unavailability instead of discarding difficult pairs, filtering or changing the law. Log the unconstrained local fresh optimum separately and verify when it is strictly admissible. Algebraic identities for fixtures may be used for testing, never to substitute a predicted answer for a measured result.

### E1. Analytic fixture with two active commands

For i=1,2 use t_i≤0, v_i=x−(1+x)t_i, Ψ=(x,t₁,t₂,v₁,v₂), expert at zero. This is a toy equality branch with two upper bounds in local units. Use x=εX. Implement generic transport and projection as well as independent scalar formulas. The horizontal solution from common t₀ is

\[
 t(x)=1-(1-t_0)\sqrt{2/[1+(1+x)^2]} .
\]

For each coordinate the fresh optimum before enforcing the bound is
\(t_f=[t_x+(1+y)(y-v_x)]/[1+(1+y)^2]\), followed by min(0,t_f). Use the quadratic with vertex t_f to compute the cost gap stably. Include a high-precision reference and check ordinary solver results against it. Test ε from 2⁻⁴ through 2⁻¹⁶, extending with higher precision if necessary. Refine both numerical steps and precision and flag the noise floor.

- **Continuous law.** Take X uniform on [−1,1]. Use t₀=−ε/2−ε^(3/2) for the least-cost shift plus buffer. Use product Gauss–Legendre quadrature, at least two orders, e.g. 32 and 64. Quadrature approximates a population law whose support and extrema are known analytically. Predict EERD/ε⁴ → 1/15 and mean squared deformation from the original rollout divided by ε² → 5/3. A larger shift t₀=−ε should preserve the first coefficient and increase the second. Report both. The unconstrained lift from zero can be physically inadmissible. Mark it as such.
- **Two atoms.** X equiprobable ±1. The cleared lift gives EERD/ε⁴ → 1/2. For each coordinate the assignment t(+ε)=0 and t(−ε)=−2(1−ε)ε/[1+(1−ε)²] gives exactly zero constrained excess. The original-anchor one-sided velocity rule keeps t=0 on the positive ray and follows the smooth lift on the negative ray. For this rule EERD/ε² → 1/4. Verify those statements independently. These are three different assignments.
- **Three atoms.** X uniform on {−1,0,1}. Allow relabeling zero as in the theorem. The cleared coefficient is 1/4. The optimal constrained coefficient is predicted to be 7/180. Solve the small QP below independently and compare with finite ε using its optimizing labels. For a separate numeric check set r=1+(t−1)√([1+(1+x)²]/2), so r=t at x=0. Set r_+=1−√([1+(1+ε)²]/2), r_0 = r_+ + 11ε²/40 and r_− = r_+ + 7ε²/20 in both coordinates, then invert. This is a witness for the limiting coefficient. Do not initialize the QP with those constants.
- **Biased-law check.** Use X uniform on [−2,−1] as a small diagnostic. Here h_i=−1/2. The minimum-norm shift for the labels alone is zero, as is the vertical-first minimum. To test the distinction for a negative h_i, check that a common d_i in (0,1/2) remains feasible on the displaced queries to first order while it is infeasible at the original expert. For the pendulum use a separate shifted-circle law if testing a nontrivial mean waypoint.

For this fixture the radial metric M=2I, the curvature vanishes and the fresh second-order radial displacement is W(X,Y)=(Y−X)²(1,1)/8. Hence the unconstrained optimal coefficient is E[(Y−X)⁴]/16. These give checks on derivative conventions.

### E2. Finite-bank QP as a small independent diagnostic

Implement on the fixture first. It is an asymptotic comparator, separate from the teacher. With atom weights p_x, let B_y contain radial gradients of active inequalities whose signed linear response attains its maximum at y. Take M positive definite on the radial coordinates. With W as above or from the physical calculation below, solve

\[
 \min_{(v_x)_x,\,\lambda_{xy}\ge0}\ \sum_{x,y}p_xp_y
 \|W(x,y)-v_y+v_x-M^{-1}B_y^\top\lambda_{xy}\|_M^2,
 \qquad \sum_x p_x v_x=0 .
\]

Only λ is nonnegative. Empty row sets contribute no multiplier. In the fixture B_+ is the identity and other B_y are empty. This formula is sharp when every active row has a unique maximizing atom and the stacked radial active gradients have full row rank. Several rows may maximize at the same atom. With ties or dependent rows, it remains a lower bound under the smooth local assumptions and a strict inward vertical direction. If that inward condition fails make no such claim. Record ranks, maximizing sets and optimizer residuals. Use the actual QP result independently of the direct small-ε measurements.

### E3. Multiply saturated pendulum

Use new dense direction sets on the scaled unit circle, independently of the two historical directions per radius. Preselect a small deterministic panel using only dynamics and first-order conditioning. Include one well-conditioned window with multiple active commands and positive inward reserve at B=8, 16 or 32 if available, one B=64 example, an interior control and an anchor failing the inward test if available. Save the selection criteria, eligible population and reasons. Include the most saturated eligible B=64 window as a stress diagnostic if affordable. Never select by achieved exponent or solver success.

For each eligible window take a logarithmic sequence of scales below the measured linearized capacity (e.g. ε=min(0.5τ,0.2ρ_lin)·2^−j for j=0,…,7). Also show their physical sizes relative to 0.5τ. Use the analytic support radius, not quadrature extrema. Compare shift plus smooth lift, constrained transport, bounded direct and the ordinary lift when feasible. Evaluate with a separate dense quadrature and double the angular resolution on selected radii. Use a staged budget, e.g. 8 directions for the integration pilot, 16/32 for convergence checks, vectorized unconstrained fresh solves when their interior status is verified. For the optional biased test choose X=(0.5,0)+(cos θ,sin θ) with uniform θ and adjust the support and step size. Compare straight and mean-waypoint paths on the same cleared reference.

Obtain the predicted coefficient from independent anchor derivatives rather than fitting measured EERD. Let N span ker J in physical controls, M=NᵀG_UU N and H_a=(a,La) on the equality branch. Compute the vertical bracket from D L[H_a] b−D L[H_b] a, verify tangency and express it in the N basis. For P[a,b]=G(H_a,H_b), the components of S(a,b) are M⁻¹ times the derivatives of P along (0,N_j). Use AD through the RK4 stages and differentiable KKT equations or differentiated solves. Verify with a second route, e.g. refined symmetric differences on repaired local paths. Differentiate the smooth continuation beyond bounds for these derivatives only. Never count an out-of-box evaluation as a physical correction.

For D'=Y−X, m=E X, use

\[
 W=\Omega(X,Y)/2-S(D',D')/4,\quad
 C_* = E\big[\|\Omega(X-m,Y-m)/2\|_M^2+
                        \|S(D',D')/4\|_M^2\big].
\]

For cleared centered transport and the cleared mean waypoint compare EERD/ε⁴ against C*. For a biased straight path predict the excess coefficient ½ E‖Ω(m,X−m)‖²_M. Compare expert deformation/ε² against E P[X,X]+dᵀG_UU d. Check the first-order common shift, actual minimum slack along the path and at every fresh projection. If C* is near zero, show absolute differences and do not infer fourth-order equality from a noisy slope. Report population predictions separately from finite-bank optima. The main empirical recovery study is a different regime. The perturbation law in this scaling study is the entire circle, with no speed-based rejection or resampling. Use sufficiently small scales when possible. Keep any speed filter as a separate audit and check its effect on the actual historical distribution.

The ordinary 10⁻⁶ endpoint tolerance is unacceptable for this scaling test. Isolate a precision profile. Require endpoint and fiber-coordinate errors small relative to ε² and cost uncertainty small relative to ε⁴. Use high precision in the analytic fixture, factored objective differences, tangential residuals and compensated sums. For example compute ‖z_X−z_Y‖²−‖z_X−z_f‖² as ⟨z_f−z_Y,2z_X−z_Y−z_f⟩ with accurate differences. Demand stability under tolerance refinement. Report raw negative excesses and noise flags. Never clip a slope into agreement or treat unresolved rows as zero.


## 7. Model error and downstream usefulness

Keep the true dynamics at g=9.81, identical queries and fixed physical weights. First vary only the analytic model gravity by relative offsets {0, ±0.02, ±0.05} in a focused bank with D=C=S=3, then the D=2.5/C=3 comparison. Reuse common results at zero. Run ordinary transport, shared reference, constrained transport and direct on matched cases. Include B=8,32,64 and predeclare the subset before seeing audit outcomes. Restore any moving-target velocity in all QPs. An optional confirmation can reuse a compatible frozen `ccil-n8-expert` model, with the original metadata and data restrictions. Use a matched expert if fitting on capped demonstrations. Do not mix in extra simulator transitions without explicit labeling.

The reviewed Pendulum implementation passes the recorded endpoint and interpolates model-target drift. Retain that protocol as the legacy arm. For the clean theory comparison use the model's own expert replay as fixed target, with no nominal drift. Mark the two target protocols explicitly. In the recorded-target arm introduce a new interior reference on the **original model-replay fiber** first, then move toward the same recorded target using the actual drift. Do not recompute the target from an imperfect repaired reference. When accounting for available torque during that path, include the common drift contribution to the linearized demand and its time parameter. An unavailable or nonsmooth learned-model derivative is a diagnostic. In particular, keep the exact teacher and clean analytic derivative tests independent of all fitted networks. No smooth theorem is inferred for arbitrary ReLU contact with kinks.

Save the following decomposition as vectors in the same local chart, using the same physical starts for the held-start experiment. Put D_err=F_true−F_model, z=(x,U) and z_E=(x_E,U_E). With replay targeting the physical residual is the model endpoint residual plus D_err(z)−D_err(z_E). With recorded targeting it is the residual against that recorded target plus D_err(z), if the recorded endpoint is F_true(z_E). Record any target offset otherwise. Check the identity before taking norms and mark winding changes. The model's prediction for its own expert is a separate quantity.

Keep `model_valid`, physical validity and useful recovery separate. A model-valid candidate must satisfy command, predicted endpoint and envelope checks. Independently validate the same commands under ordinary and refined dynamics. The primary pendulum statistic is the fraction of all starts with at least one recovered horizon using the first model-valid restart for each method and horizon, subject to physical audit. Reproduce the legacy definition, also report multi-step-only, per-horizon and joint start–horizon statistics. This coverage statistic uses retrospective audit over horizons. Do not present it as a deployable horizon selector. Retain the original selection protocol where bootstrap checks exist. For a common deployable diagnostic, choose the first model-valid horizon in ascending order, before seeing truth, or use a predeclared single horizon. Count a failed deployment as baseline BC with zero incremental benefit. Report both raw and verified outcomes.

Under the original BC continuation report upright-step gain, occupancy and final 100-step hold where defined, including true gains at the first K actions and physical distance after B separately. Use the same frozen policy and initial condition in each paired no-correction branch. Useful recovery additionally requires positive gain. Across collection limits a new BC is an additional intervention. Put same-BC sensitivity in a separate table or omit cross-policy causal claims. No generic claim of better post-trained student performance follows from this experiment.

## 8. Required outputs and delivery checks

Produce tidy machine-readable tables, versioned data dictionaries and a compact human report. Retain references to source manifests, trajectories, drawn perturbations, proposals and log files. Use scalable storage for dense runs. Include the following.

- Provenance diff, exact reproduction status with missing fields, configuration matrix, data and bank hashes, saturation frequencies by horizon, directional blocks, tangentially infeasible counts and strict inward margins. Count 50 anchor windows per horizon and eight perturbations per window on the original full bank, never merge these units.
- Reachability classification tables by horizon, radius, cap, target, winding and envelope status. Include unresolved counts, margin brackets, recovered witnesses, oracle cost and disagreements. Agreement with a trained model does not certify anything about physical reachability.
- For D=3 with fixed S=3 show the paired C=3/C=4 transition table (both, only old, only new, neither), plus possible and verified recovery at each cap. Count gains among cases already physically feasible at 3, newly feasible at 4 and still uncertain. For a per-start statement, aggregate the reachability logic over the same horizons as the outcome. A start is ruled out only if all included horizons are ruled out for the matching event. Separately report gains among fixed-winding reachable cases, and solver misses on physical witnesses. Keep the four metric crossover cells together.
- Plot recovery and useful recovery versus horizon and radius with attempt counts. Show D=2.5/C=3 versus D=3/C=3 prominently. Alongside the aggregate distribution use a paired anchor plot and separate strata for nominal saturation and first-order reserve. Provide a diagram of a representative reachable strip, query, target and actual teacher paths, with units and an explicit choice rule independent of method wins.
- For the boundary comparison report head-to-head counts, reference cost, unavailable fraction, nominal distortion, endpoint residuals, minimum clearance, torque profiles, handoff error, success over all queries and success on the same known-reachable subset. Separate fallback rows. For scaling, export raw pairs, precision flags, coefficients, slope windows and plots with theoretical limits drawn as analytic predictions. Include the two-atom counterexample and the independent three-atom check.
- Report paired absolute differences in percentage points with raw counts. Resample complete independent source episodes or independently generated pools, retaining paired starts, horizons and methods within each cluster. Use reproducible cluster bootstrap draws where meaningful. With only eight demonstrations, show per-episode results, leave-one-episode-out sensitivity, and qualify intervals as exploratory. Provide optional replication on new data seeds, e.g. 3322–3325, fixed in advance and separate from reconstruction. Never treat 2,400 correlated pairs as independent or use BC fit seeds as independent physics banks.
- Record wall-clock time, derivative/rollout calls, solver status, repairs, budgets and resource type. Include failure traces and action sequences. Preserve recovery dashboards and optional W&B-compatible tags while keeping default future diagnostic runs local and tracking disabled unless the researcher opts in. Export PDF and PNG in the existing figure style.

Write automated checks for unchanged legacy defaults, cap isolation, stage hashes, unit conversions, matched pairing, population versus empirical extrema, independent action bounds after BC handoff, endpoint drift, blocked versus infeasible, and correct restart aggregation. Include separate researcher-run numeric tests for two-substep Jacobians, reversed control order and substep inversion, determinant ordering, known forward witnesses, one-step and two-step cases, terminal tolerance outside the exact center, angular wraps, split versus direct on short horizons, B=64 concatenation, conservative unresolved outcomes, impossible targets and the analytic fixtures. Never require experimental rates to equal a claim as a unit test. Preserve historical outputs even when updating source invalidates their legacy resume hash. Use a new run namespace.

Supply a dedicated runbook and CLI, for example `python -m rechunk recovery pendulum-boundary` or a separately documented subcommand. Match project style. Provide profiles for read-only audit, small pilot, original bank, additional independent seeds, boundary-scaling study and optional model mismatch. Support side-effect-free `--plan`, stage/condition selection, deterministic sharding, workers, atomic resume and report-only aggregation. Make the simulation-only path independent of optional Torch training where practicable. Prevent simultaneous writes and include settings, cap semantics and code changes in cache keys. Estimate numbers of queries, pairs, solves and fits before execution. Use job-size estimates rather than invented GPU hours.

The researcher will run the numerical diagnostics on the workstation. Keep parallel float64 corrections CPU-based. If offering an expensive optional fit grid, prepare compatible Peano launch commands using the current project launchers and a configurable repository root. Consult `RUN_PHASE1.md` and the researcher's quickstart. Do not guess a cluster path, copy a ChronoTree path, assume a CPU queue or allocate GPUs for CPU-only geometry by default. Existing GPU options are `aiq` with `gpu:b200:1` and `gpuq` with `gpu:h200:1`, subject to live verification by the researcher. Provide explicit resource selection, preview, log directory creation, submission, monitoring and resume instructions only when relevant. Never execute them.

### Required final response to the researcher

List changed paths and limitations. Give ordered, copyable commands from the repository root for environment checks, historical audit, dry plan, synthetic tests, researcher-run numerical checks, small pilot, oracle, frozen paired limits, solver ablations, scaling, mismatch and final figures. State what to inspect before each expensive step, where files appear, how to rerun one troublesome start, how to resume, and how to avoid overwriting existing experiments. Distinguish the smallest paper-ready sequence from optional replications. Say exactly what was tested and what remains unrun. Stop there.
