# Torque saturation in ReCHUNK

## What goes wrong

Our pendulum obeys $\ddot\theta=u-9.81\sin\theta$, with torque $-3\le u_k\le 3$ at every 20 ms step. **Saturation** means the motor is already at a torque limit. A command of $+3$ is legal, but the motor cannot supply $+3.1$.

ReCHUNK starts with an expert sequence $U^E$ of $B$ torques. We gradually move the initial state $x(s)$ from the expert state at $s=0$ to a perturbed state at $s=1$. At each value of $s$, we adjust the entire sequence $U(s)$ to keep the final angle and angular velocity at the expert endpoint while minimizing local changes to the rollout. This is the horizontal lift.

The current solver computes a direction $v=dU/ds$ before checking torque limits. If $u_k=3$ and $v_k>0$, every positive step in that direction exceeds the limit. Halving the step cannot fix this. Clipping the torque can break the endpoint constraint.

In our exact-dynamics experiment, torque bounds blocked **2,023 of 2,400 multi-step attempts**. A separate bounded optimizer recovered the endpoint in **209 of those same start–horizon pairs**. A rejected lift alone cannot establish that recovery is impossible.

## Proposed change (untested)

Let $E(s,U)$ be the terminal state error and $\Psi(s,U)$ the stacked, scaled states and actions. At each step, solve the quadratic program

$$
\begin{aligned}
\min_v\quad & \tfrac12\|\partial_s\Psi+D_U\Psi\,v\|_2^2\\
\text{subject to}\quad & D_U E\,v=-\partial_s E,\\
& v_k\le 0 \quad\text{if }u_k=3,\\
& v_k\ge 0 \quad\text{if }u_k=-3.
\end{aligned}
$$

This lets saturated commands move inward or stay fixed while other commands compensate. The inequalities only protect infinitesimal steps. For finite steps, detect when a torque reaches a limit, recompute the direction there, and enforce the bounds during nonlinear endpoint repair.

## Questions for discussion

- How should we handle torques entering and leaving saturation without numerical oscillation?
- If no feasible direction exists along this path, should we change the path or switch to bounded direct optimization? What geometric guarantees would survive?
