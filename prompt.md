# ReCHUNK | Implement experiments 0, 1 and 2, then hand control to Riccardo

## 1. Assignment and execution boundary

You are Codex working in the researcher's **workstation repository**. Implement a runnable, auditable first tranche of the ReCHUNK experiments for an ICML submission. Deliver working code, tests, configurations, plotting code that reads saved data, local commands, Peano Slurm launchers and a step-by-step operator guide. Complete all three first-phase implementations in this task. Stop after the implementation and handoff. The researcher will execute every experiment.

**Do not run experiments yourself.** This applies even to quick tests of scientific pipelines, small pilots, individual data points, tiny training jobs, baseline reproduction, numerical sweeps, trajectory collection, simulator resets or rollouts, teacher generation, empirical coefficient checks and figure generation. Do not fetch the dataset, start an experiment tracker, connect to Peano, transfer files, allocate GPUs, submit jobs or run commands on the cluster. Do not start background work. Never interpret a requirement to implement, verify or reproduce a measurement as permission to execute it.

Allowed local checks are repository inspection, static analysis, syntax and formatting checks, parsing configs, shell syntax checks, offline CLI help and manifest validation with no scientific execution or side effects, and isolated software unit tests on invented fixtures. Examples include checking slice indices, a tiny arbitrary matrix solve, quadrature weights on a polynomial and a mock scheduler parser. Isolate these tests so no import, fixture, hook or test discovery launches scientific work. Write numerical, simulator and integration tests as a separate user-run suite excluded from default collection. If unsure whether a check would execute an experiment, provide the exact command to the researcher and leave it unrun. State which checks actually ran.

Inspect any local repository instructions, working tree, existing packages, configurations, dataset adapters and launchers first. Reuse correct existing work. Preserve uncommitted changes and don't edit the paper. If the repository is empty, bootstrap a small self-contained Python package named `rechunk`. If present, read `method_corrective.tex`, `formulation.tex`, `appendix/geometry.tex`, `appendix/toy_protocol.tex`, `ReCHUNK-theory.tex` and `hpc_quickstart.md` for context. This prompt contains the essential definitions and Peano details so it works without those files or any earlier chat. The two-link protocol below supersedes the older main scalar experiment. The single-demo protocol here requires post-training from the same pretrained policy. Document any necessary departures, including any from the manuscript. Resolve routine engineering choices yourself.

### Deliver now

| ID | Deliverable | Default machine |
|---|---|---|
| 0 | Two-link arm, exact local fibers, independent coefficients, numerical EERD, symmetry control, paper figure and diagnostics | Workstation CPU, float64 |
| 0 supplement | Scaled mean waypoint and original scalar analytic regression case | Workstation CPU |
| 1 | Momentum-dependent planar reaching with a forbidden disk, exact plant, geometric teacher and pedagogical figure | Workstation CPU |
| 2 | Single-policy-demonstration Push-T, learned dynamics, matched post-training, controlled handoffs, recovery maps and an early physical teacher check | Workstation for preparation and light diagnostics, Peano for expensive training, generation and evaluation |
| Handoff | Explicit user-run sequence, dependency checks, pilot and full manifests, resumption, accounting, aggregation and troubleshooting | Clearly mark the machine at every step |

Do not implement experiments 3, 4 or the entire experiment 5 suite in this pass. Section 9 records their designs. Implement only the portion of the teacher-quality check needed to interpret experiment 2. A missing dependency for one experiment must not block implementing the others. Never silently substitute tasks, suppress failed methods, or fill empirical result files with expected values. There is no requirement that ReCHUNK win.

## 2. Scientific contract and shared implementation

The goal is to distinguish three questions. Does the geometry attain the predicted local expected excess rollout deformation (EERD)? What motion does the geometry generate? Can imitation of these targets enlarge the recovery region of a policy trained on one successful demonstration? Separate the evidence for each.

Use Python, NumPy, SciPy and Matplotlib for the analytic work. Use an appropriate double-precision autodiff system for derivatives and PyTorch or the existing equivalent for the learned components. Avoid a dependency on GPU libraries or a simulator for experiments 0 and 1. Make extras for the benchmark environment and training explicit. Pin mutually compatible dependencies and runtime versions in reproducible environment definitions. Prefer existing infrastructure if compatible. Keep experiment-specific mathematical reference implementations independent of the shared production solver.

Expose composable stages, for example `python -m rechunk ...` or repository-native equivalents. Provide named frozen configs and overridable paths, devices and seeds. Use one stage implementation behind workstation commands and Slurm wrappers. Supply lightweight `doctor` and `plan` modes that inspect dependencies and validate the run graph without executing it. No network or heavy computation on import. Do not have a build, install or test hook start a scientific job. Do not rely on notebooks or manual editing of source files.

### 2.1 Timeline, anchor and labels

Use zero-based indices and half-open slices everywhere. At time \(t\), the observation precedes the action. Store the **actual applied command** in the history. Use the same physical time convention for the simulator, dataset and model.

\[
 h_t=(o_{t-1},o_t,a_{t-1}),\qquad
 F(h_t,a_t)=(o_t,f(h_t,a_t),a_t).
\]

\(\Phi_j(h,U)\) denotes \(j\) repeated transitions from \(h\) using \(U[0:j]\). Use hats for learned rollouts. Preserve the exact history shift, predict only the new observation. Static context such as a fixed goal is copied exactly.

- \(H\) is the action prediction length, \(K\) the executed prefix and \(B\) the correction window. The policy executes the first \(K\) actions, observes again and resamples. For experiments 1 and 2 start with \(H=16,\ K=4,\ B=8\). Experiment 0 has \(K=3,\ B=4\) and no policy.
- At a recorded history \(h_t^E\) set \(q=t+K\), \(P^E=a^E[t:q]\), \(U^E=a^E[q:q+B]\). Require real history and a complete future through \(q+H\) for the corresponding checks, within the episode. Disallow accidental padding, off-by-one windows and crossing episode boundaries.
- With frozen-policy prefix \(P=C^\pi_t[0:K]\), the synthetic input is \(\hat h_q=\hat\Phi_K(h_t^E,P)\). Replay the **expert** prefix with the very same model to get \(\hat h^E=\hat\Phi_K(h_t^E,P^E)\). Set \(\hat y^E=\hat\Phi_B(\hat h^E,U^E)\). This yields an exactly feasible anchor. Record the mismatch with the real \(h_q^E,h_{q+B}^E\) separately.
- Find \(U^\dagger\) such that \(\hat\Phi_B(\hat h_q,U^\dagger)=\hat y^E\). Match the full terminal history, including the last command, in ReCHUNK and direct optimization. In particular \(u_{B-1}=u^E_{B-1}\). If eliminating these variables, retain the equality in final validation. Check all coordinates, including redundant ones.
- The student training example is \((\hat h_q,[U^\dagger,a^E[q+B:q+H]])\), exactly \(H\) commands. Validate the recorded suffix starting at the actual numerical model endpoint. Keep anchors, original phase, expert identity, future observations, solver information and privileged simulator state out of the student input. At deployment the student calls no teacher, trajectory lookup or world model.

### 2.2 Production geometric solver for experiments 1 and 2

Define \(z=(h,U)\), \(Z_j(z)=(\Phi_j(h,U),u_j)\) for \(0\le j<B\), and \(\Psi(z)=\operatorname{stack}_j W_j^{1/2}Z_j(z)\). In fixed standardized coordinates use \(W_j=I/B\) by default for experiments 1 and 2, and allow explicit physically scaled weights for the planar figure. Experiment 0 uses \(I\) with **no** division by \(B\). Record the transformations, units and \(W_j\).

Given source path \(P(s)=(1-s)P^E+sP\), recompute \(h(s)=\Phi_K(h_t^E,P(s))\) and \(\dot h(s)\) using a Jacobian-vector product through that prefix. Interpolation of independently computed histories changes the method. Start at \(U(0)=U^E\). With \(E(h,U)=\Phi_B(h,U)\), write

\[
 G=(D\Psi)^\top D\Psi,\quad M=G_{UU},\quad N=G_{Uh},
 \quad A=E_h,\quad D=E_U .
\]

At each predictor evaluation solve for the horizontal velocity

\[
 \begin{bmatrix}M&D^\top\\D&0\end{bmatrix}
 \binom{\dot U}{\nu}=-\binom{N\dot h}{A\dot h}.
\]

The mixed block \(N\dot h\) is essential. Compute it efficiently as a vector product when appropriate. Freeze the model parameters during teacher construction while preserving gradients with respect to inputs. Use differentiable operations, no accidental detachments or reduced precision in these derivatives. Use solves and a rank-revealing weighted QR/SVD as needed. For example, whiten with \(M\), find the unrestricted minimizer \(v_0=-M^{-1}N\dot h\), then solve for the minimum \(M\)-norm change that satisfies \(D v=-A\dot h\). Measure the residual in the original coordinates. Consistent redundant rows are allowed. A genuine incompatible right-hand side, unacceptable conditioning or unstable rank must be flagged. Record the independent endpoint dimension, active rank, singular spectrum, nullity and relative cutoff. Distinguish a unique feasible correction from a nonzero-dimensional choice of corrections.

Use adaptive predictor–corrector continuation, with an embedded integrator or step doubling and a separate endpoint repair at fixed \(h(s)\). A repair uses a minimum-weight step \(D\Delta U=\hat y^E-E(h,U)\) and re-evaluates the nonlinear endpoint, with damping/backtracking. Reduce the path step on failed repair, excessive local integration error, or violated bounds. Put explicit limits on retries, minimum step, iterations and accepted steps. Keep endpoint error and transport integration error separate. A large projection that changes the chosen branch is a failure even if its final residual is small. Do not silently relax the endpoint, clip a solved correction or swap in a different teacher. Check the actual final rollout.

Initial settings from the draft for these experiments are relative integration tolerance \(10^{-5}\), absolute \(10^{-7}\), maximum path step \(0.05\), relative rank cutoff \(10^{-6}\), normalized endpoint tolerance \(10^{-6}\) for the planar plant and \(10^{-4}\) for the learned model. Expose a stricter tolerance option. Use a documented norm, scaling and separate compatibility threshold. Include a user-run convergence check, the linear-dynamics check and a fixed action metric \(M=I/B,\ N=0\) using the same solver machinery.

**Direct rollout comparator.** At the prescribed query solve

\[
 \min_U\ \tfrac12\|\Psi(\hat h_q,U)-\Psi(\hat h^E,U^E)\|^2
 \quad\text{subject to}\quad E(\hat h_q,U)=\hat y^E .
\]

Use a genuine constrained nonlinear solver with gradients, initialized at \(U^E\), common bounds, independent constraints when needed and full residual checks. Log solver status, feasibility and stationarity. An endpoint-only penalty or a single linearized update would be a different baseline. Use the same model, rollout features, action conventions, thresholds and queries as the lift. Report costs including unsuccessful attempts. Keep a fixed-metric lift available as a teacher diagnostic. Do not spend the first phase implementing a full ablation grid.

For the learned teacher, start with a small diagnostic subset of the bank before costly generation. The 12-by-16 endpoint derivative in the default Push-T configuration has exactly four null directions if full row rank holds. Its shape alone guarantees neither full rank nor feasibility. For a learned model, spurious tiny sensitivities can masquerade as controllability, especially out of contact. Expose singular spectra, the required change in actions and the actual physical benefit together.

## 3. Experiment 0 | Torque-controlled two-link arm

This is the main test of the sharp **local** predictions of Theorem 1. Use a standalone CPU reference implementation. The researcher provided prior analytic and numerical checks from a separate session. Treat them as reference values only. Reconstruct the coefficients from derivatives and the measurements from fresh computation when the researcher runs the code. A prior image or script is unnecessary.

### 3.1 Exact mechanical system

Use two horizontal massless unit links with unit point masses at their endpoints, no gravity. Use deviation coordinates about \(\bar q=(0,\theta)\), no angle wrapping, and dimensionless commands \(u=\Delta t^2\tau\). For \(\alpha=\theta+q_2\) with \(q_2\) here the **second joint component**, define

\[
 M_\theta(q)=
 \begin{bmatrix}3+2\cos\alpha&1+\cos\alpha\\1+\cos\alpha&1\end{bmatrix},
 \qquad
 C_\theta(q,v)=\sin\alpha
 \binom{-2v_1v_2-v_2^2}{v_1^2}.
\]

Elsewhere \(q_j\) denotes the two-vector at **time index** \(j\). Semi-implicit Euler gives

\[
 q_{j+1}=2q_j-q_{j-1}+M_\theta(q_j)^{-1}
 [u_j-C_\theta(q_j,q_j-q_{j-1})],\qquad h_j=(q_{j-1},q_j,u_{j-1}).
\]

The expert is stationary at zero in these coordinates. Use \(\theta=\pi/2\) (bent) and \(\theta=0\) (extended). No inequalities or support gates. Use \(K=3,B=4\), observation and action dimensions 2, history and terminal dimensions 6, chunk dimension 8, local fiber dimension 2. Denote \(M_\circ=M_\theta(0)\), to keep equilibrium evaluation distinct from choosing \(\theta=0\).

Enumerate every \(Z\in\{-1,+1\}^4\) with probability \(1/16\). Define

\[
 X_q=(Z_1+\beta,Z_2+\beta),\quad X_v=(Z_3,Z_4),\quad
 X=(X_q,X_v),\quad m=(\beta,\beta,0,0),\quad x=\varepsilon X ,
\]

with \(\beta\in\{0,1\}\). For scaled coordinates \(x=(x_q,x_v)\) take the three actual commands

\[
 P(x)=(M_\circ(x_q-2x_v),\ M_\circ(-x_q+3x_v),\ 0).
\]

Roll them through the nonlinear plant from the zero history to obtain \(h(x)=(a(x),b(x),0)\). Here \(a=x_q-x_v+O(\|x\|^2)\), \(b=x_q+O(\|x\|^2)\) are checks only. The prefix is linear in \(x\), so straight segments in \(x\) implement the intended prefix homotopy.

Use exactly these positive scales, sorted in this order.

```text
0.0001  0.00015  0.00022  0.00032  0.00047  0.00068  0.001  0.0015
0.0022  0.0032   0.0047   0.0068   0.01     0.015    0.022  0.032  0.04  0.05
```

### 3.2 Exact local fiber and reduced embedding

Reset the time index at the query. The endpoint is \(q_3=q_4=u_3=0\). The last dynamics imply \(M_\circ q_2+C_\theta(0,-q_2)=0\), hence \(q_2=0\) on the regular branch through zero. Parameterize it by \(r=q_1\in\mathbb R^2\). Define

\[
 \mathcal U(a,b,c)=M_\theta(b)(c-2b+a)+C_\theta(b,b-a),
\]
\[
 U(x,r)=\left(\mathcal U(a,b,r),\mathcal U(b,r,0),
               \mathcal U(r,0,0),0\right).
\]

Compute this exact inverse dynamics, including the Coriolis term of \(u_2\). Verify the terminal equality by independent forward simulation from the nonlinear query history. The full rollout consists of \((h_j,u_j)\) at \(j=0,1,2,3\) with \(W_j=I\). The squared discrepancy between two such rollouts is

\[
 \|\Delta a\|^2+2\|\Delta b\|^2+2\|\Delta r\|^2+
 2\sum_{j=0}^2\|\Delta u_j\|^2 .
\]

The first two terms are constant for projection between fixed base points. They do not affect horizontal velocities or EERD. Use the reduced embedding

\[
 R(x,r)=\sqrt2\,(r,u_0,u_1,u_2)\in\mathbb R^8,\quad
 G=R_r^\top R_r,\quad L=-G^{-1}R_r^\top R_x.
\]

For raw rollout-distance diagnostics include the dropped terms. Check \(G_0=2(I+6M_\circ^2)\), which at \(\theta=\pi/2\) is \(\left[\begin{smallmatrix}122&48\\48&26\end{smallmatrix}\right]\). All three methods must agree to first order with \(r=(I+6M_\circ^2)^{-1}M_\circ^2(4b-a)+O(\|(a,b)\|^2)\).

### 3.3 Teachers and the fresh solve

For each angle, bias, scale and query compute each assignment separately.

1. Direct optimization minimizes \(\|R(x,r)-R(0,0)\|^2\) on the local fiber.
2. Straight ReCHUNK integrates \(dr/ds=L(x(s),r(s))\dot x(s)\) from \(r=0\) along \(0\to\varepsilon X\).
3. Mean-waypoint ReCHUNK integrates along \(0\to\varepsilon m\to\varepsilon X\). Carry the terminal fiber coordinate of the first leg into the second. Skip zero-length legs. For \(\beta=0\) both lifts must coincide.

For each method, set \(z_X=R(\varepsilon X,r_X)\). For **all 256 ordered pairs**, including the 16 diagonal pairs, solve

\[
 r^\star_{Y|X}=\arg\min_s\ell(s),\qquad
 \ell(s)=\|R(\varepsilon Y,s)-z_X\|^2,\qquad
 \mathcal J_\varepsilon=\frac1{256}\sum_{X,Y}
 [\ell(r_Y)-\ell(r^\star_{Y|X})].
\]

The source \(z_X\) changes with the teacher. Solve a fresh problem for each ordered pair and teacher, including the direct teacher. Reusing the projection from the expert anchor is wrong. The directed mean must equal the symmetrized mean by exchangeability. Store all pair IDs and directed values. Use the exact discrete mean without bootstrapping quadrature points. The complete main grid has 216 method/angle/bias/scale cells and 55,296 directed entries before supplements. Do not silently drop nonconverged cells or average over an incomplete distribution.

### 3.4 Numerical safeguards for quartic and sixth-order effects

- Use double precision throughout. When using JAX enable x64 before creating any arrays. Integrate with DOP853, relative tolerance \(3\cdot10^{-12}\), a small explicitly configured absolute tolerance appropriate for the smallest perturbations, and a tighter refinement option. Check termination and retain solver diagnostics. Avoid the looser production settings in this reference computation.
- Use Newton solves for the two-dimensional direct and fresh projection problems. Use analytic derivatives, double-precision AD or complex-step derivatives of holomorphic expressions where appropriate. Avoid conjugation, real casts, absolute values, clipping or angle wrapping in complex-step paths. Do not naively nest complex steps for second derivatives. Use the true Hessian of the full squared norm, including the residual-weighted second derivatives and the factor of two. Check its positive definiteness at each local solution. Start near the known branch, log steps, residuals and minimum eigenvalue. Ensure stationarity resolves differences of order \(\varepsilon^3\) at the smallest scale. A generic optimization tolerance may accept the initialization.
- Subtracting nearly equal \(O(\varepsilon^2)\) costs obscures the \(O(\varepsilon^6)\) signal. Define \(\delta=r_Y-r^\star\). Compute the primary excess using the stationary integral identity

\[
 \int_0^1(1-t)\,\delta^\top\nabla^2\ell(r^\star+t\delta)\,\delta\,dt .
\]

Use five-node Gauss–Legendre quadrature mapped to \([0,1]\), including the factor \(1/2\) in the weights. At an approximate minimizer the exact Taylor identity also includes \(\nabla\ell(r^\star)^\top\delta\). Log the size of that term, compare with the integrated excess at pair and aggregate levels, refine or flag unresolved minima. Handle exact-zero cases explicitly. Keep naive subtraction as a diagnostic only. Check against it where well resolved and against a higher quadrature order and tighter solver settings on a prescribed small subset. Never rectify, take absolute values or add a plotting floor to hide numerical errors.
- Log full terminal residuals, numerical ranks, first-order agreement, diagonal excess, symmetry and refinement diagnostics. Include a small **user-run** consistency test between the reduced lift and the general KKT solver under matched weights, tight tolerances and no learned-data gates. The reduced computation supplies the main figure.

### 3.5 Independent predictions from anchor derivatives

Build a separate routine which uses only anchor derivatives, the discrete distribution and the formulas below. Do not fit limits from the measurement curves or feed regression constants into any teacher. It is legitimate to share the physical definitions. Prefer an independent differentiation path or analytic derivative checks. In the natural coordinate \(r\), all derivatives below are evaluated at \((x,r)=(0,0)\).

\[
 J=R_r,\quad K_x=R_x,\quad G_0=J^\top J,\quad
 L_0=-G_0^{-1}J^\top K_x,\quad
 \mathcal H_i=K_x e_i+JL_0 e_i,\quad
 D_i=D(R_r)[(e_i,L_0e_i)].
\]
\[
 A_{ij}=G_0^{-1}D_i^\top\mathcal H_j,\quad
 S_{ij}=A_{ij}+A_{ji},\qquad \Omega_{ij}=A_{ji}-A_{ij}.
\]

Here \(S,\Omega\) map two base directions to a 2-vector. Check symmetry and skew symmetry, including the sign of \(\Omega\). Let \(D=Y-X,\ A_c=\Omega(X-m,Y-m)/2,\ T=S(D,D)/4,\ b_X=\Omega(m,X)/2\). Use \(\|v\|_{G_0}^2=v^\top G_0v\) and the population variance \(\operatorname{Var}_{G_0}(v)=\mathbb E\|v-\mathbb Ev\|_{G_0}^2\). Calculate

\[
 C_\star=\mathbb E[\|A_c\|_{G_0}^2+\|T\|_{G_0}^2],\qquad
 C_{\rm mean}=C_\star,\qquad
 C_{\rm straight}=C_\star+2\operatorname{Var}_{G_0}(b_X),
\]
\[
 C_{\rm dir}=C_\star+
 2\operatorname{Var}_{G_0}(-S(X,X)/4-b_X).
\]

The scaled perturbation \(\varepsilon X\) belongs in measured trajectories. Use unscaled \(X,Y\) for the limit calculation. These variance formulas refer to second-order **radial** fiber coordinates, which differ from \(r=q_1\). Do not estimate those coefficients by dividing \(r\) by \(\varepsilon^2\).

**Researcher's reference checks, not outputs.** For the bent elbow the curvature and vertical-gradient contributions to \(C_\star\) should be approximately 0.7393484619 and 11.7956334592, summing to 12.5349819211.

| Teacher | Limit, centered | Limit, biased | Prior finite-scale check at \(10^{-4}\), centered | Prior finite-scale check at \(10^{-4}\), biased |
|---|---:|---:|---:|---:|
| Direct | 15.305611 | 24.513026 | 15.305622 | 24.508568 |
| Straight | 12.534982 | 13.826549 | 12.534995 | 13.825699 |
| Mean waypoint | 12.534982 | 12.534982 | 12.534995 | 12.536576 |

Expect relative differences from limits below roughly 0.02% at the smallest scale in this configuration and roundoff-level endpoint residuals (previously below \(10^{-14}\)). Treat these as diagnostic expectations. Use rounded-reference tolerances, disclose discrepancies and never adjust data or select a slope interval to force agreement.

### 3.6 Symmetry control, figures and supplements

At \(\theta=0\), reflection gives \(R(-x,-r)=-R(x,r)\) and \(D^2 R(0,0)=0\). Thus \(S=\Omega=0\) and all quartic coefficients vanish. For smooth local teachers and projections, reflection and first-order agreement remove the quadratic discrepancy, leaving \(O(\varepsilon^3)\) in fiber coordinates and hence \(O(\varepsilon^6)\) excess. This argument reverses the waypoint as well as the perturbations. A measured slope near six is evidence of a nonzero sixth-order term for these choices. It is stronger than what follows from the quartic theorem alone and does not prove a universal nonzero sixth-order coefficient.

Produce a four-panel paper figure named `ReCHUNK-two-link-arm` in vector PDF and high-resolution PNG. Top row shows log-log EERD by scale with centered and biased columns, both elbows, all methods and slope-4 and slope-6 guides. Bottom row shows bent-elbow \(\mathcal J_\varepsilon/\varepsilon^4\) and predicted limits in the corresponding columns. Mark coincident centered curves honestly, using distinct markers or a shared label. Estimate slopes by least squares on log values on the fixed inclusive interval \([10^{-4},10^{-3}]\). Flag unresolved, missing or nonpositive values. Include extended-arm \(\mathcal J/\varepsilon^6\) in diagnostics. Save compact tables of slopes, predicted and measured limits, relative error, reductions, residuals, raw distances and reference comparison separately from the numerical plots.

Provide separate optional user commands for two supplements.

- **Waypoint sweep.** On the biased bent arm use \(0\to\lambda\varepsilon m\to\varepsilon X\) for \(\lambda=-1,-0.5,\ldots,3\) and a small set of scales including \(10^{-4}\) and \(10^{-3}\). Overlay the independent prediction \(C_\star+(C_{\rm straight}-C_\star)(\lambda-1)^2\). The scalar polynomial from earlier discussions does not apply to the arm.
- **Scalar appendix regression case.** Use \(o_{j+1}=o_{j-1}+u_j+\kappa o_j^2,\ h_j=(o_{j-1},o_j,u_{j-1})\), zero anchor, \(K=3,B=4,W_j=I\). Take \((a,b)=\varepsilon(Z_1,\beta+Z_2)\) with independent signs. The prefix \(p_0=b-\kappa a^2,\ p_1=a-\kappa p_0^2,\ p_2=0\) reaches \((a,b,0)\). The fiber is \(U(r)=(r-a-\kappa b^2,-b-\kappa r^2,-r,0)\). Use straight and waypoint segments in the \((a,b)\) chart, with \(dr=(da+2\kappa(b-r)\,db)/(3+4\kappa^2r^2)\). Minimize the scalar squared rollout objective independently using its real stationary roots. Enumerate all 16 ordered pairs. For \(\kappa=1\), limits in direct/straight/mean order are \((16,12,12)/27\) centered and \((32,16,12)/27\) biased. For \(\kappa=0\) the excess vanishes. Keep this separate from the arm. No CCIL comparison is needed for the theorem figure.

Neither lower EERD nor exact model endpoint equality proves improved downstream success. Do not present raw pairwise distance as EERD.

## 4. Experiment 1 | Show what a corrective chunk does

Build a deterministic, workstation-only illustration with exact dynamics. Use the same production lift and direct solver as in experiment 2 with an analytic plant adapter. No policy training is needed.

\[
 v_{k+1}=v_k+0.05\left[u_k-0.2v_k-0.4\sqrt{\|v_k\|^2+0.05^2}\,v_k\right],
 \qquad p_{k+1}=p_k+0.05v_{k+1}.
\]

Here \(p,v,u\in\mathbb R^2\), componentwise force limits are \([-4,4]\), and a forbidden disk of radius 0.25 m is centered at the origin. Observation is \((p,g)\), with constant target \(g\). Velocity is recovered from two positions. Remove only redundant goal equations from the numerical solve and verify them in full. Match both terminal positions and the last force. The metric does not ensure collision avoidance.

1. Use 160 transitions from \((-0.8,0)\) at rest to \((0.8,0)\) via \((0,\pm0.5)\). Generate smooth upper and lower references using minimum-jerk time laws per leg, for example \(10s^3-15s^4+6s^5\), and exact discrete inverse dynamics for the required forces. Include a short terminal hold. Check by forward rollout, at least 3 cm clearance beyond the disk, final position error below 3 cm, speed below 0.05 m/s and force feasibility. Record any failure. Do not repair demonstrations with hidden state changes.
2. On the recorded approach and turn, perturb the first \(K=4\) forces at reproducible predeclared phases. Include zero and signed axis pulses of 0.25, 0.5 and 1.0 in force units. Use \(B=8,H=16\). Record the attempted and actual commands and any saturation. Execute the continuation after each query with unchanged expert actions, direct rollout optimization, fixed action metric and the rollout-metric lift. Check the suffix. Record all attempts including failures. Oracle feasibility includes physical obstacles and bounds. Check clearance along the line segments between samples as well as at the nodes.
3. Add a deliberately constructed same-position, different-arrival-velocity example. Prescribe small opposite offsets at the penultimate prefix position with an identical last position. Reconstruct the entire prefix by discrete inverse dynamics, verify by forward simulation and report achieved velocities, final applied commands and feasibility. Opposite history velocities at the same position should be legible. Use bounded offsets consistent with the plant.
4. Save the transported correction and rollout on a fixed grid of path parameters \(s\) including both ends. Distinguish the homotopy parameter from physical time. Report endpoint error at \(B\), progress at \(K\), clearance, effort and route identity determined by the signed crossing of the obstacle's vertical centerline. Mark collisions and ambiguous crossings separately. Include the affine sanity variant with the nonlinear drag term disabled and inactive constraints, for which direct and transport should agree up to tolerance.
5. Produce one clean four-panel PDF and PNG. Show the demonstration and deviation, unchanged continuation, the family of transported feasible continuations, and a close-up of the two arrivals with different velocity arrows. Use a solid first \(K\) and dashed remaining \(B-K\), mark the rejoin event and show the actual obstacle and goal at equal aspect. Draw intermediate solutions faintly. Use a whole-task inset plus a local zoom if the deviations are too small. Select illustrative examples from a fixed config, document the choice and retain all failures in the output table. Keep the comparison with direct in a companion figure if visually crowded. Do not claim a student was trained in this example.

## 5. Experiment 2 | Single-demonstration Push-T recovery

### 5.1 Design and data boundaries

Train the dynamics predictor on all designated **training** episodes. Train each base policy separately on exactly one selected training episode. Post-train clones of that base with different supervision and evaluate from that reference's own starting configuration, with controlled deviations and natural policy drift. This is a privileged dynamics-data condition. Every table and run manifest must state \(N_{\rm policy}=1\) and the actual \(N_{\rm WM}\). The learned dynamics sees many demonstration actions. Do not claim total one-demonstration learning or held-out-start generalization.

Use state-based Push-T in the first phase. Prefer the public Diffusion Policy dataset and matching Pymunk environment or a verified compatible adapter in the repository. Useful implementation references are [the upstream repository](https://github.com/real-stanford/diffusion_policy), [data collection](https://github.com/real-stanford/diffusion_policy/blob/main/demo_pusht.py), [the environment](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/env/pusht/pusht_env.py) and [the public dataset archive](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip). Supply user-run download, checksum, extraction and local-path options with a manifest inspector. Do not assume remote compute nodes have Internet. Record the pinned simulator, Pymunk and dataset versions, code revisions, control frequency, PD targets, substeps, reset conventions, legacy options, object geometry and units. Do not mix labels from different dataset versions with unverified initial states or controls.

- Split whole episodes before windows or normalization. With the expected 206 episodes use 165 for dynamics training and 41 for validation. Prefer verified public split IDs when they correspond to the same data. Otherwise generate the split reproducibly with seed 0, save the IDs and explicitly call it a new split. Never assume that episode IDs match across exports. If counts differ, surface the discrepancy before a paper run. A separate simulator-start evaluation belongs to phase 2.
- Use \(o=(p_x,p_y,T_x,T_y,\theta_T)\), \(a\in\mathbb R^2\) is the absolute pusher target, and \(h=(o_{t-1},o_t,a_{t-1})\in\mathbb R^{12}\). Work on the rigid pose manifold. If starting from keypoints, fit and check a rigid T, including angle convention. Unwrap the angle over each trajectory with consistent online branch tracking, use local differences and shortest wrapped angular errors for reporting. Do not add independent redundant keypoint or sine/cosine endpoint equalities. Handle channel-specific units and conversion between physical and normalized spaces explicitly.
- Use one fixed observation transform for both history slots and one action transform for both prior and current actions. Fit dynamics scalers from its training set only, and use one-demo-only statistics or fixed environment ranges for the policy, with explicit conversions at interfaces and protection against constant features. Avoid any policy selection using other demonstrations. Keep raw and normalized endpoints distinct. Fix how the first policy history is constructed from reset, for example a repeated first observation and a documented neutral target, and apply that convention consistently to the corresponding training example or use a specified common warm-up. Never look up a future action at reset. Keep natural rollouts and expert-prefix handoffs separate.
- Keep episode IDs, step indices, applied commands and timestamps. Confirm from the adapter that \(a_t\) takes \(o_t\) toward \(o_{t+1}\) and that goals and environment actions match. Reject cross-boundary windows, accidental terminal padding and post-success handoffs.

### 5.2 Replay audit before learning

Provide a separate **user-run** replay audit and report. This is critical. A recorded pose typically omits velocity and contact solver state. Pasting a recorded pose into a running simulator can create artificial recovery problems.

1. Recover the correct episode reset using documented seeds or exact native initialization. Verify trajectory IDs and the initial pose. Replay the recorded applied targets in the pinned simulator from reset. Compare time-aligned pusher and block positions, shortest angular error, coverage, first contact, step lengths and nominal success. Allow the simulator's success convention to end an episode. Check legacy reset ordering, PD gains, center of gravity, damping, float precision and off-by-one indexing before treating a mismatch as a method failure.
2. Define explicit replay-fidelity tolerances in the config, in physical units, before comparing any learned method. Record per-episode traces, exclusion reasons and a full eligibility table. Eligibility requires reproducible initialization, acceptable replay through the reference windows, enough valid windows and a successful reference for the success study. Select the first eligible episodes in a documented seeded ordering of the training set. Use one for the pilot and a nested set of five for the full run if the protocol remains frozen, expandable to ten. Never choose by ReCHUNK performance or label yield.
3. If exact save/restore does not preserve contact dynamics, rebuild each branch by deterministic replay from reset with identical prefix actions. Test that a restored state and a replayed state give the same subsequent observations, contact status, reward and termination under identical probe actions. Restore the policy's observation and applied-action history too. Use complete state restoration only after this check. Avoid invented zero velocities in mid-trajectory.
4. If too few trustworthy public episodes can be reconstructed, produce a clear diagnostic and support a separately named simulator-native reference input with complete reset provenance and a user-run recording or import path. If using a successful deterministic re-recording of a public action sequence, save the actual resulting state trajectory as a new reference and disclose the changed condition. Do not silently mix protocols, label an approximate pose reset as exact, or use these evaluation branches as new dynamics training examples.

The pilot may use the first eligible reference and seed of the full manifest for a wiring check. If pilot outcomes change scientific settings, keep a fixed, separate development reference out of the confirmatory five and freeze new manifests before expansion.

### 5.3 Shared world model and frozen FM base

Implement both components with checkpoints, resume, deterministic seed streams, batched inference and optional efficient accelerator use. Include CPU support for debugging and headless simulation. Keep high-precision teacher computations separate from any mixed-precision student training.

**World model.** Start with the manuscript's residual next-observation model with three hidden layers of width 256 and SiLU nonlinearities, inputs \((h_t,a_t)\) and squared error on normalized next observations. Copy the history shift explicitly. Fit only on training demonstration transitions. Select by a fixed validation criterion and report one-step and unrolled errors at \(K,K+B,K+H\), including object pose and circular errors and contact-stratified failures. Cache one frozen predictor and calibration per split/seed and reuse it across references and all branches. Provide a differentiable float64 teacher copy with a user-run output consistency check. Never fit it on simulator counterfactuals, augmented pairs or test rollouts.

**Policy.** Train on all valid history/chunk pairs of the selected single trajectory with \(H=16\). Use conditional flow matching

\[
 z\sim\mathcal N(0,I),\quad \tau\sim U[0,1],\quad
 C_\tau=(1-\tau)z+\tau C,\qquad
 \mathcal L=\mathbb E\|v_\theta(C_\tau,\tau\mid h)-(C-z)\|^2.
\]

Use a conditional temporal transformer with positional and continuous time embeddings and a two-layer history encoder. Provide the manuscript architecture preset with six blocks, width 256, eight heads, FF width 1024, encoder width 256, AdamW learning rate \(3\cdot10^{-4}\), weight decay \(10^{-4}\), batch 256, EMA 0.999 and eight Heun steps (16 network evaluations). Provide a smaller pilot preset and document every difference. For this single-demo diagnostic use fixed configurable pretraining and post-training step budgets, for example 10,000 + 5,000 updates for a starting full configuration and a much cheaper pipeline pilot. These are engineering defaults, not measured optimum budgets. Keep the manuscript's 100,000-update multi-demo option for later. Make the model and policy schedules explicit, including warm-up, validation/checkpoint cadence and the checkpoint choice. No test return or performance on another demonstration may select a one-demo FM checkpoint.

At inference, start from fresh noise every call, integrate to 1, invert the action transformation, apply the environment bounds to the commanded prefix and record the actual commands. Replan every \(K=4\) actions. The predictor provides no test-time feedback. Keep the frozen base model, its EMA, normalizers and state immutable. Fork every post-training arm identically with documented optimizer, scheduler and EMA initialization. Pair RNG streams across arms wherever possible without making successive policy samples identical.

### 5.4 Training queries, calibration and teachers

Create a deterministic, cached proposal bank keyed by episode, phase, time, seed, draw number, condition, frozen base and model fingerprint. Reuse across query-conditioned methods. Ensure all eligible \(t\) admit the full window. Balance phases and record the sampling law and repeats. Implement two separately reported proposal conditions.

- **Natural.** Draw fresh chunks at demonstration histories from the frozen base. Execute exactly the sampled first \(K\) actions through the learned dynamics. Keep near-zero deviations and corresponding zero-yield events visible.
- **Perturbation-assisted.** Add a small, reproducible perturbation to the same sampled command prefixes before the learned rollout, clip only to command limits and record applied values. As a starting protocol use continuous signed offsets in a disk of radius one pusher radius, plus a configured temporal profile. Keep the larger magnitudes and specified temporal profiles or phases for test only. Record the exact support. Generate no training labels from the evaluation grid.

Record drift in observations, previous action, position, angle and finite-difference velocity. Report collapse when a memorized policy emits almost identical prefixes. Do not pool assisted and natural data to hide collapse. Include both conditions in the full design. Start with about 1,000 attempted proposals per reference/seed/condition for the full teacher bank and a configurable small fixed subset for the pilot. Use stable IDs and resumable shards. The same trained base checkpoint must generate both conditions.

**Shared learned-model filters.** Before running the teachers, freeze calibration on dynamics-validation episodes. Use five-nearest-neighbor distance of the standardized joint history/action pair to training transitions, with a threshold at the 99th percentile of validation distances. Set explicit validation-based anchor and suffix error tolerances for the relevant horizons and a shared action-deviation limit. Document any grid, chosen statistic and units, and lock them without simulator test returns. Compute endpoint and query replay error, validate action and support limits along the rollout, record conditioning and rank, require final endpoint tolerance and actual improvement over replaying \(U^E\) from the same predicted query. Use a defined positive numerical margin and disclose it. Check the entire recorded suffix from the computed endpoint. Flag when a gate is inapplicable. For oracle experiment 1 remove learned-model support checks. Never filter learned labels on realized simulator improvement.

For every attempt retain primary and all available secondary rejection reasons, solver diagnostics, number of model and derivative calls, time, base and label IDs, raw and normalized metrics, and accepted status. Include failed attempts in cost and yield. Distinguish no drift, incompatible Jacobian, failed integration/optimization, bounds, support, anchor, endpoint, improvement and suffix failures. Batch expensive computation when possible, chunk nearest-neighbor and Jacobian operations, cache invariant rollouts and avoid rerunning accepted or rejected IDs on restart.

**CCIL comparison for the recovery maps.** Implement a clearly labeled common-model one-step DisturbedAction adaptation, isolated from the ReCHUNK teacher and the direct baseline. Consult [CCIL, section 6 and appendix C.3](https://personalrobotics.github.io/CCIL/static/pdf/ke2025ccil.pdf), [the public implementation](https://github.com/personalrobotics/CCIL) and [the Push-T study](https://github.com/personalrobotics/il-supervision-benchmarks/blob/main/docs/studies/pusht.md) if available. The phase-1 adapter is a controlled comparison, not a claim to have reproduced the published regularized model.

- Perturb the first demonstrated command at a source index \(q\), constrain it to the legal range and solve for a nearby predecessor with the same **successor observation pair** as the one-step expert replay. With exact shift, the current observation is fixed. Solve locally over the older pose, holding the preceding applied command fixed to the source value for this common-model variant. Include a nominal replay error check against the recorded successor. Specify the noise scale in normalized action units, solver, support checks and budget. Use a pose representation and verify validity rather than solving unconstrained keypoint coordinates.
- Do **not** impose equality of the last-action slot at the one-step successor. That would force the disturbed command to equal the expert command. For a successor at \(q+1\), the synthetic chunk is \([\tilde a_q,a^E[q+1:q+H]]\). Validate the continuation with the actual retained command in the model history. Log successor and suffix discrepancies and any predecessor plausibility limits. Do not describe an arbitrary predecessor as physically reachable. If adding a prefix-reachability restriction, report it as a different variant with its own acceptance rate.
- CCIL generates its own inputs. Match source times, attempted-label budget, post-training exposure and tuning allowance. Its one-step successor check and support criteria should be meaningful for that generator. Do not apply a ReCHUNK-specific full-history endpoint gate that would rule out the baseline by construction. Never count nearest neighbors as labels for exactly the same query. Report coverage of the frozen learner bank in pose and arrival velocity. There is no need to rerun an identical CCIL arm for each proposal type if all its inputs are unchanged.

### 5.5 Early physical teacher check, before large student runs

Implement this narrow part of experiment 5 now. Provide a standalone user command after pilot label generation and before the researcher launches many post-training jobs. It addresses whether a world-model solution actually helps in the simulator.

For a fixed stratified subset of attempts, replay the reference to \(t\), execute exactly the same applied proposal \(P\) in the simulator, restore the resulting branch independently for each continuation and compare \(U^E\) with the direct and transported blocks. The generator saw only model predictions. The physical reference is the corresponding expert replay at \(q+k\), never the learned target \(\hat y^E\). Compute

\[
 \Delta_k=
 d_{\rm phys}(h_{q+k}^{\rm unchanged},h_{q+k}^{E})-
 d_{\rm phys}(h_{q+k}^{\rm corrected},h_{q+k}^{E}),\quad k\in\{K,B\}.
\]

Define \(d_{\rm phys}\) explicitly, for example the RMS of normalized pose errors in both history frames with wrapped angular differences. Report individual physical pusher/object position, rotation, velocity and previous command errors separately so metric scaling cannot conceal failures. Include the discrepancy between the predicted and reached query, predicted versus realized improvement, endpoint errors, suffix follow-through and approach/contact/rotation strata.

Report acceptance, the fraction improved among accepted attempts, the fraction helped over **all attempts**, and the paired mean/median benefit. For rejected attempts define the operational fallback as unchanged continuation, hence zero improvement. Preserve unmeasurable cases and their reasons. Report early successful termination separately from failures, do not invent missing endpoints. Compare the lift and direct on their common accepted subset and on the complete attempt bank. Report CCIL's separate input coverage, never assume its synthetic predecessor exists as the same simulator branch.

Produce a plain-text summary and a predicted-versus-realized recovery plot. If replay is inconsistent, no labels pass, or realized benefits are absent, flag this visibly and point to relevant diagnostics. Require a separate user launch for the full training stage. Do not automatically proceed based on a threshold, tune the learned teacher against the test simulator or exclude difficult attempts. Preserve a clear distinction between pilot development references and confirmatory reporting if the protocol changes after inspection.

### 5.6 Matched post-training

Keep a frozen, unmodified base row. Clone the same pretrained weights for every post-training arm. Make all of the following available in the full experiment-2 manifest.

| Arm | Supervision during the extra updates |
|---|---|
| Continued BC | Resample only the single demonstration, equal updates and total examples |
| Source-matched duplication | For each accepted synthetic example use its original \((h_q^E,C_q^E)\) instead, with exactly the same source frequency |
| Copied target | Use the lift's accepted synthetic history and the unaltered \(C_q^E\) |
| One-step CCIL adaptation | Its own valid predecessors, corrective first command and expert suffix |
| Direct | Same model and query bank as ReCHUNK, full constrained rollout projection |
| ReCHUNK | Rollout-metric horizontal transport of the expert correction |

Use the same optimizer reset or restoration policy, steps, batch size, sampling schedule, pre/post EMA handling and checkpoint rule. Default to 50% original examples and 50% added examples for all augmented arms. Make this fraction configurable. Match source duplication to each relevant generator or shared cohort, including CCIL's distinct source histogram when applicable. The copied-target control inherits the corresponding accepted IDs without a spurious requirement that the copied target improve the endpoint.

Provide two explicitly named analyses. The controlled direct-versus-lift contrast uses the exact intersection of accepted IDs, with identical example frequencies and random draws. In a separate equal-attempt comparison each teacher uses all its accepted labels. Include an equal-count option for comparing generators with distinct input distributions, with fixed seeded subsampling. Report actual distinct examples and total exposures. Avoid multiplying identical runs when conditions reduce to the same data and optimizer state. If an arm yields zero examples, retain the result, label the zero yield and use the equal-update BC fallback. If the intersection is empty, the paired supervision contrast is unavailable even if the fallback scores are reported.

The straight prefix lift is the primary Push-T teacher. The true distribution mean is available only in experiment 0. If supporting a mean-waypoint option in Push-T, estimate it per anchor from an independent bank of frozen training-prefix draws using training information alone. Carry the ending \(U\) across the two segments, record sample size and validity of the intermediate leg and label this as a separate optional ablation.

### 5.7 Handoff design and actual closed-loop evaluation

Use a separate, fixed evaluation manifest, with held-out draws and disturbances. Three types of trials answer different questions.

1. **Nominal policy rollouts.** Start each policy from its own reference's matching reset and let it control the entire episode with fresh samples and replanning every \(K\). No external disturbance or future expert information. Estimate natural drift, including whether the base already saturates success.
2. **Natural handoffs.** Replay to a predefined expert phase, execute a fresh held-out frozen-base prefix, save the resulting physical state and history, then hand the identical branch to every student. This separates student recovery from differences between their initial prefixes.
3. **Controlled handoffs.** Replay to the phase and add a controlled physical target offset to the expert command prefix before returning control to each policy. Thus the zero offset follows the expert up to handoff. Save all applied targets and the reached history. Use the same remaining episode budget, simulator initialization and matched sampling randomness per comparison. No teleportation, test-time teacher, observation fabrication or state resets at contact.

Define approach, initial contact, sustained pushing, rotation and final alignment from the **unperturbed reference** using deterministic recorded contact information or fixed geometry/velocity thresholds. Freeze phase extraction before evaluating any student. Require room for the prefix and subsequent evaluation and choose pre-success anchors. Document fallback and missing-phase rules, overlap, terminal events and phase counts. Do not pass phase to the student.

Construct a local frame from the nominal pusher motion or contact tangent and normal, frozen over the pulse. State how to handle nearly stationary motion. With \(r_p\) the simulator pusher radius, the proposed full grid along each axis is \(r_p\{-2,-1,-0.5,0,0.5,1,2\}\). Apply the combined offset in **absolute target coordinates** during the executed prefix and clip to valid commands. Save requested and achieved perturbations, saturation and position and finite-difference velocity error at handoff. Provide a second configurable temporal profile (for example a sign-changing impulse), reserved for testing. The pose/velocity distinction must be based on measured errors. A particular target pulse need not produce a pure physical displacement.

Compute peak **raw geometric coverage** of the goal by the T from handoff onward and success at coverage \(\ge0.95\). Also store the native reward, native success flag, termination/truncation and the exact implementation's threshold convention. Some environments clip a normalized reward, so recompute or retrieve actual overlap rather than thresholding that reward as coverage. Do not count pre-handoff peaks as recovery. Retain all scheduled cases in the attempt ledger. Report a prefix terminating before control transfers as its own outcome, using the same denominator rule across arms. Report unconditional task success and conditional post-handoff recovery separately when they differ.

For each policy, phase and perturbation, estimate success from repeated independent draws. Produce comparable heatmaps with identical spatial axes, fixed color scale 0–1, counts, visible missing cells, a marker at zero disturbance, the training-perturbation region if applicable and a signed difference map. Keep requested command offsets distinct from attained physical errors. Overlaying the training region requires matching coordinates. Show base, equal-update BC, CCIL adaptation, direct and ReCHUNK prominently, with the duplication and copied-target controls available. Also report success-versus-magnitude curves, peak coverage and recovery time.

Primary scalar recovery score is mean success over the declared discrete perturbation distribution, equally weighted by phase and reference, with a separate zero-offset score. Give the quadrature rule if reporting an actual area in physical units. A uniform average on the nonuniform grid is not a continuous area integral. Preserve the difference between executing a teacher block open loop for \(B\) and a policy replanning after \(K\). A deployment episode has no access to recorded suffixes.

## 6. Workload, output discipline and uncertainty

Provide a practical progression, with separate invocations and explicit estimated job counts before any submission. The researcher controls every transition. Use named profiles with clear config differences, not hardcoded machine-specific scientific semantics.

| Profile | Suggested scope |
|---|---|
| Software | Offline config and manifest validation, no experiments |
| Workstation reference | Experiments 0 and 1, plus optional supplements, CPU only |
| Push-T preparation | Public data staging, split, replay and branch fidelity, reference selection, reproducible pilot plan |
| Peano pilot A | One seed, one reference, small architecture, short schedules, e.g. 64 proposals per condition, direct/lift labels and the early teacher check |
| Peano pilot B | Same pilot inputs, at least frozen base, continued BC, duplication, copied target, direct, ReCHUNK and CCIL adaptation, two phases, small 3×3 grid, two draws per cell |
| Full, explicitly opt-in | Five designated references × five training seeds, both proposal conditions, full teacher bank and matched arms, up to five phases, 7×7 grid, configurable sample count (start at five draws per cell) |

Budget every factor. The full Cartesian product can be large. Make pilot the safe default and require an explicit full profile. Never silently start a full array. Share the world model per seed, the base per seed/reference, the proposal bank per condition and the handoffs per matched evaluation. Deduplicate identical controls. Support a reduced pilot-to-full ladder (one reference across seeds, then more references). Make high-cost sensitivities separately opt-in. Expose shard sizes, limits on simultaneous jobs, memory/time requests and CPU/GPU assignments. Prefer batching independent policies or simulator instances where correctness allows. Keep preparation and lightweight aggregation on the workstation. Put costly student/WM training, large derivative workloads and large evaluations on Peano. Allow CPU-heavy evaluation to run locally without assuming Peano has a usable CPU-only partition.

**Run provenance.** Assign immutable run IDs from resolved config, code state, dependency versions, data/split and parent checkpoint IDs. Store stage-specific manifests, hardware and precision, all seeds, times, revisions, command lines without secrets, complete attempt tables, raw per-rollout and per-pair data, summaries and figures. Use atomic writes, completion sentinels, shard ledgers and explicit resume behavior. Avoid one gigantic shared writable results file. Detect stale parents, duplicate cases, failed jobs, missing shards and changed configs before reuse. Support restart with optimizer, EMA, RNG and sampler state. Keep datasets, checkpoints, logs and environment directories out of version control. No external tracker or remote upload by default. Allow offline logging.

**Statistics.** Report per-reference, per-seed, per-phase and aggregate metrics with paired method contrasts. Preserve the pairing of the same disturbances, noise IDs and initial conditions across methods. For the full study use 95% paired bootstrap intervals with 10,000 resamples. Account for the crossed seed and reference design, for example by separately resampling seed IDs and reference IDs, then paired rollout replicates inside each cell. Preserve the fixed test grid's weights. Record effective group counts and missingness. Do not count overlapping windows, pixels, solver iterations or individual grid cells as independent training trials. Do not manufacture population intervals for a single pilot seed or deterministic EERD enumeration. Mark pilot outputs as preliminary. Treat the known training starts as part of this design, not as independent held-out tasks.

Write plotting and aggregation commands that operate on saved outputs only and never trigger scientific stages. Emit machine-readable data and publication-quality PDF/PNG figures with units, readable labels, colorblind-friendly encodings, and fixed legend conventions, plus compact CSV and LaTeX tables. Clearly distinguish predictions from freshly measured results. Generate a short failure summary for incomplete runs.

## 7. Peano handoff | Write launchers for the researcher, execute none

These cluster facts come from the researcher's quickstart dated 16 December 2026. Preserve them in the guide, and have the user verify current limits. The SSH alias is `peano`. The example for ChronoTree mentions `/hpc/home/phi/rvalperga/chronotree`, `stmem.doctor` and unrelated student launchers. Those refer to another project. Never change that project, import its modules or hardcode its path as the destination. Use the actual ReCHUNK checkout or a configurable suggested new path such as `/hpc/home/phi/rvalperga/rechunk`, explicitly identified as unverified. Respect where the researcher launches SSH. In the quickstart it is from the laptop. Give a transfer route if the workstation has no Peano alias.

### 7.1 Guide and deployment

Write a step-by-step operator guide, for example `RUN_PHASE1.md`, and a concise root README pointer. Include commands in separate blocks for the workstation, SSH client, Peano login node, scheduled compute jobs and local retrieval. Use the actual repository, package and environment names. Minimize variables the user must supply. Define each placeholder once, state which machine owns every path, and provide safe quoting. Explain what each command does, its prerequisites, which outputs to expect and how to recognize failure. Do not copy illustrative commands referring to files that do not exist.

Include explicit steps to prepare a clean local environment, run isolated tests and the user-only numerical tests, run the arm and reaching on the workstation, stage the dataset once, audit replay, freeze the selected manifest, synchronize project files, prepare a compatible Peano virtual environment and verify it. Use a user-invoked Git checkout or non-destructive file transfer such as rsync without deletion. Include untracked source needed for execution, exclude local virtual environments, caches, secrets, unrelated artifacts and heavy outputs, and stage data separately with hashes. Never require committing or pushing private work as part of setup. Do not copy an environment between machines. If cluster package downloads are unavailable, explain an offline dependency staging option. Do not invent a Python/CUDA module, Slurm account, QoS or filesystem policy. Provide discovery commands and a clear CPU versus accelerator environment choice.

The user will run commands in the appropriate shells. A Peano login session begins along these lines.

```bash
# On the machine configured with this alias
ssh peano
```

```bash
# On Peano's login node, after the project has been staged
module load slurm/slurm/25.05
export RECHUNK_ROOT=/hpc/home/phi/rvalperga/rechunk  # proposed path, adjust if needed
cd "$RECHUNK_ROOT"
mkdir -p hpc/logs
sinfo -o '%P %D %l %G'
```

Slurm opens stdout/stderr **before** the job script starts. Create the log directories from the project root before submission. Run expensive work via the scheduler only. The reported partitions are below.

| Partition | GPU hardware | Request |
|---|---|---|
| `aiq` | 7–8 NVIDIA B200 per node | `--partition=aiq --gres=gpu:b200:1` |
| `gpuq` | 4 NVIDIA H200 per node | `--partition=gpuq --gres=gpu:h200:1` |
| `defq` | Default, previously reported zero nodes | Avoid relying on the default |

Both GPU partitions had a reported 100-hour time limit at the last check. Account limits can be lower. Choose modest, overridable stage-specific times. Allow resumption and require explicit GPU/partition pairs. Do not use a 100-hour blanket request.

### 7.2 Launchers and dry run

Implement a short GPU check matching the installed package, plus stage wrappers for training the shared model, base training, query/label generation, pilot diagnostics, post-training and evaluation. Use a GPU check template like this, replacing the module path and CLI arguments to match the delivered code.

```bash
#!/usr/bin/env bash
#SBATCH --job-name=rechunk_gpu
#SBATCH --partition=aiq
#SBATCH --gres=gpu:b200:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=hpc/logs/%x_%j.out
#SBATCH --error=hpc/logs/%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
srun .venv/bin/python -m rechunk.doctor --device cuda:0
```

The user-run GPU check should print framework, runtime, assigned GPU, supported architecture, environment and a tiny CUDA functionality check. Do not hardcode a global GPU index or override Slurm's visible devices. Confirm that the chosen framework build supports the requested accelerator. Provide standalone B200 and H200 submission examples with partition and GRES overrides **before** the script name. Keep the 10-minute settings specific to the check. For larger jobs choose resources per stage and expose overrides.

Generate immutable manifests, one task per indexed row with deterministic outputs. Use arrays where useful, `%A_%a` logs for arrays and a configurable concurrency cap. Make an offline planning command that prints exact rows, parent artifacts, estimated counts and sbatch commands and **cannot submit**. A separate explicit user invocation is needed for submission. Handle singleton jobs, zero-row manifests, job-ID capture and array bounds correctly. Use `afterok` dependencies or explicit completed-artifact checks, avoiding unnecessary recomputation. Never make pilot A automatically launch the full study. A failed stage must not create a success sentinel. Allow a user to list and resubmit only missing or failed rows with a preserved mapping to the original manifest.

For the user-facing guide, give working equivalents of the following from the actual project root, including the correct job names, paths and log names.

```bash
mkdir -p hpc/logs
job=$(sbatch --parsable hpc/gpu_check.sbatch)
job=${job%%;*}
echo "$job"
squeue -u "$USER"
tail -n 40 "hpc/logs/rechunk_gpu_$job.out" "hpc/logs/rechunk_gpu_$job.err"
sacct -j "$job" --format=JobID,State,ExitCode,Elapsed,NodeList
# H200 alternative, instead of the default B200 submission
# sbatch --parsable --partition=gpuq --gres=gpu:h200:1 hpc/gpu_check.sbatch
# To cancel just the selected job if necessary
# scancel "$job"
```

Explain pending versus running and how to handle canceled, timed-out, out-of-memory and failed tasks. Include exact status, checkpoint inspection, resume, array monitoring, results-only retrieval, validation and aggregation commands. Do not assume a user has permission to run heavy analysis on the login node. Prefer small result tables for transfer and keep a clear path to raw traces if needed.

## 8. Required checks and final handoff

Write two isolated suites. **Only the first is allowed during your implementation.**

1. Pure software tests using artificial inputs. Cover config parsing, half-open slices, no split leakage, IDs, seed derivation, rank-aware linear solves on toy matrices, quadrature weights, paired aggregation with dummy data, transform round trips, job argument quoting and offline manifests. Keep Slurm and network mocked. No environment creation, plant evaluation or model training.
2. User-run numerical and integration checks. Include arm reachable prefix and full endpoint, reduced/full equality, zero-order and first-order identities, all 256 pairs, fresh projections, skew/symmetric tensor checks, independent coefficients, sixth-order stability, general/reduced KKT agreement, planar affine equivalence and obstacle checks, Push-T recorded timing, pose wrapping, reset/replay/clone fidelity, finite-difference versus AD directional derivatives, frozen anchor and no-op prefix, mixed block and tangent residuals, copied label and suffix indexing, CCIL observation-shift semantics, post-training initialization identity, fallback behavior, handoff pairing, RNG restoration and checkpoint resume. Mark computational prerequisites and provide inexpensive checks ahead of any full sweep. Keep integration tests out of automated defaults. Do not run these checks yourself.

Before handing back the repository, inspect what you wrote. Check that CLI names in the guide exist, imports are inert, path and dependency names agree, shell scripts parse, unit checks are isolated, configs are complete, substitutions are valid and no step defaults to launching a campaign. Provide any outstanding limitations honestly. Do not say scientific checks passed or that the implementation is empirically verified.

Your final reply to the researcher must be usable without reading this prompt. Give them a numbered **copy-and-paste run sequence** in your final answer as well as a fuller guide in the repository. Include at minimum these milestones.

1. Workstation setup and environment checks, input paths and user-run test commands.
2. Experiment 0 reference calculation, plots, interpretation of checks and optional supplements.
3. Experiment 1 visualization and feasibility report.
4. Push-T download or import, split, reproducible replay audit and explicit reference selection.
5. Sync and setup on Peano, Slurm module, logs, GPU check and H200 alternative.
6. Pilot A, monitoring, exact summaries to inspect for replay, drift, model accuracy, yield and physical correction.
7. Pilot B, how to check the recovery maps and matched controls, then a clearly separate optional full plan showing the expected number of jobs before the researcher submits.
8. Resume or cancel a specific job, copy results back, aggregate locally and find each figure/table. Report actual checks you ran, scientific steps you deliberately left unrun, unverified machine assumptions and any missing inputs.

If some settings require discovery on the actual machines, make this a short explicit step with a command and explain how to choose the value. Do not end with a generic suggestion to consult the README. Once the first phase and guide are implemented, **stop and wait for Riccardo's next instruction**.

## 9. Later research roadmap | Context only, no implementation now

Keep future interfaces practical. Do not add a generic framework for hypothetical tasks. The scientific plan for later is below.

- **3. Tabletop manipulation with privileged differentiable dynamics.** Investigate MuJoCo Playground's [PandaPickCube](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/manipulation/franka_emika_panda/pick.py) with MJX-JAX, explicitly choosing a differentiable backend. This is lifting and bringing a cube to an elevated target. First check full-control-step directional derivatives against finite differences, rank and yield in free motion, closure and sustained grasp. Include actuator targets and relevant internal state. Choose horizon in physical time. Reuse single-reference post-training and handoff maps for approach, closure and lift, measuring grasp, lift, target attainment and drops.
- **4. Competitive comparison.** Push-T with matched policy and world-model counts of 41/41 and 165/165 on nested training episodes, independent reset seeds and nominal/disturbed scores. Contrast achieved pose-dominated and velocity-dominated errors, not only injected commands. The exact two-frame shift fixes the current pose under a one-step successor constraint. Test whether a longer recovery horizon improves positional coverage while retaining velocity recovery. Reproduce the reference CCIL continuity-regularized model separately from the common-model adapter. Include macro-action CCIL, fixed metric, direct, duplication and copied-target controls. Compare on Meta-World CoffeePush and CoffeePull first, then DrawerClose and ButtonPress if time permits, 50 demos/task, nominal and noisy success and return. Replicate selected findings with Diffusion Policy.
- **5. Expanded world-model and teacher analysis.** Extend the early physical check across tasks and model quality levels. Separate oracle and learned models, query errors, endpoint sensitivity errors, action-only optimization, one-shot sensitivity, fixed metric, rollout metric, mixed block, horizons, model support, acceptance, cost, common accepted subsets and all-attempt performance. Measure closed-loop progress when \(B>K\). Investigate whether lower EERD is associated with better student recovery. Avoid asserting this relationship from the local theorem.

End of instructions. Implement phase 1 only. Leave every experiment and job submission to the researcher.

