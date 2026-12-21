# Experiment 1B · A differentiable planar push

This controlled task uses a kinematic circular tool to push a freely translating and rotating rigid T. Its ground truth is the **discrete simulator** in [pushing.py](../rechunk/recovery/pushing.py). Push-T in Experiment 2 has different geometry, actuation, observability and contact dynamics. This experiment isolates the effects of replacing a known transition map with a learned one.

## What the camera shows

The disk starts on the left. It approaches, pushes the top bar off center, then follows a shallow arc as the object rotates clockwise. The tool brakes and withdraws. The goal is the fixed object pose \((0.23,0.02,-1.2)\) in metres and radians, chosen near the endpoint of that designed motion. The example tests local recovery around a known successful maneuver. It cannot establish generalization across tasks, objects or targets.

The state \(x=(p_x,p_y,q_x,q_y,\theta,v_x,v_y,\omega)\) stores tool center, object center of mass, unwrapped counterclockwise angle, object velocity and object angular velocity. It is fully observed. The action \(u\) sets the tool velocity in m/s for 50 ms, bounded to ±0.25 per component. The solver enforces bounds separately from the smooth dynamics. The goal error is the larger of the translation error divided by 2 cm and the absolute shortest angular error divided by 0.15 rad. A state satisfies the goal when both ratios are at most one. A trajectory visiting the goal and subsequently losing it is distinct from a successful terminal pose.

## Contact model

Nine equal circular plates, each of radius 35 mm, are fixed on one rigid frame. Their centers have 40 mm spacing. Five make up the bar, with four more down the stem. The tool radius is 35 mm. The idealized plates overlap and each contributes independently to mass and contact. The center of mass is their mean and the moment of inertia is
\(I=m(R^2/2 + \operatorname{mean}_i\|r_i\|^2)\) for total mass \(m=1\) kg and offsets \(r_i\) from the center of mass.

For each plate, let \(n\) point from the tool to its center, let \(t\) be \(n\) rotated counterclockwise by 90°, and let \(w_n,w_t\) be the components of tool velocity relative to the plate surface. Surface velocity includes the angular term at lever arm \(c_i=R_\theta r_i-Rn\). Distance uses \(\sqrt{d_x^2+d_y^2+10^{-18}}\) m to regularize coincident centers. For nonnegative overlap \(a=\max(0,R+R_p-d)\) and \(z=1+3 w_n\), forces on the object are

\[
F_n=700\frac{a^3}{a^2+0.001^2}\frac{z+\sqrt{z^2+0.01}}{2},
\qquad
F_t=0.42 F_n\tanh(w_t/0.08).
\]

The normal spring has a twice continuously differentiable onset and vanishes at separation. The damping term keeps the normal force nonnegative. Friction opposes relative slip. The simulator sums \(f_i=F_n n + F_t t\) and torques \(c_i\times f_i\). Contact indicates strictly positive overlap at the **observed** state. A brief touch between observations can be absent from this diagnostic.

A step uses four equal substeps of length \(h=0.0125\) s. Each computes the current wrench, applies exponential viscous drag to the old velocity (rates 9/s translational and 11/s rotational), adds the impulse \(h(F_x/m,F_y/m,\tau/I)\), and integrates pose using that updated velocity. The tool advances by \(hu\). Finite penetration is part of compliant mechanics. This model has no walls or gravity-driven tipping and never injects collision impulses from a separate engine.

The analytic Jacobian propagates derivatives through every substep, including changing normals, contact levers, friction and torque. In free space, object response to a tool action is **exactly zero** if the whole step is clear. Low endpoint rank can thus be physically correct. A learned model can invent controllability in these cases. Transport scales the eight state components by \((0.1,0.1,0.1,0.1,1,0.2,0.2,2)\) and actions by 0.25. Angles stay continuous in the tangent computation and are wrapped when measuring physical error.

## Where the data comes from

The single policy demonstration uses a fixed start, the piecewise-linear velocity plan in `_commands`, and 96 actual simulator transitions over 4.8 s. The policy receives no additional demonstrations from the world-model bank.

The world-model training set includes this reference as episode 0. Other training episodes and all validation episodes vary tool and object starts and add smoothly interpolated Gaussian velocity noise (17 knots per axis, standard deviation 0.045 m/s), clipped at the action limits. These are exploratory trajectories. Their inclusion is independent of task success. Separate deterministic random streams are keyed by seed, split and episode, so adding more episodes preserves the existing prefix. Only the exact simulator generates observations. No correction, branch replay or policy evaluation enters model fitting.

## Model comparison

[The two models](../rechunk/recovery/pushing_learning.py) share the kinematic tool update \(p'=p+0.05u\). Each predicts object motion with a three-hidden-layer SiLU network. Both use the same training windows, optimizer update count, sampler, normalization, validation cadence and checkpoint criterion. The model configurations differ jointly in inputs, inductive biases and training objective, so this comparison alone cannot isolate each contributor.

| Model | Input and update | Objective |
|---|---|---|
| `standard` | Absolute positions, sine and cosine of object angle, object velocity and tool command. Predict pose increments via mean velocity and residual changes of velocity. | Each transition in the sampled window starts at the recorded state. |
| `multistep` | Relative tool position, both velocities in the rotating object frame, angular velocity and signed disk gaps. Predict a local residual on top of fitted free-motion decay. | Initialize once at the recorded state and backpropagate through all subsequent predictions. |

For the geometry-aware model, compute the gaps both now and after constant-velocity extrapolation of the two bodies. The inputs include \(\tanh(g_i/0.008)\) for these signed gaps. A smooth gate \(\operatorname{sigmoid}(\operatorname{logsumexp}_i(-g_i/0.0025))\) modulates the residual as contact becomes likely. Two pairs of learned scalar factors attenuate free translation and rotation for the mean and final velocities. The network receives no exact force, simulator derivative or future observation.

For both losses, average squared error over all six object coordinates in normalized units, wrapping angle differences. Sample complete within-episode windows with replacement. Clip gradient norm at one. Both models select the earliest minimum of normalized **recursive** validation RMSE over all coordinates, steps and legal validation windows. Overlapping windows are dependent. Treat this as a model-selection diagnostic. Physical evaluation of held-out perturbations addresses a different question.

The selected weights are stored in `model.pt`. The latest validation boundary, optimizer, sampler and best model are retained in `resume.pt`. `learning.csv` records validation history and `validation.json` identifies the selected update. Networks train in float32. Every teacher rollout and input Jacobian uses the same frozen float64 network on CPU. [Numerical checks](../scientific_checks/test_pushing_data.py) compare exact and learned derivatives with central differences, test rigid transformations, force signs and free-space behavior, check transition alignment and verify checkpoint reload and deterministic restart on small fixtures.
