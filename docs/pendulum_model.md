# Pendulum dynamics and model training

Experiment 1A is a controlled adaptation of the CCIL authors’ [Pendulum study](https://github.com/personalrobotics/il-supervision-benchmarks/blob/main/docs/studies/pendulum.md) and [multi-step protocol](https://github.com/personalrobotics/il-supervision-benchmarks/blob/main/docs/studies/recovery-learned.md). It recreates the setup locally. Published numerical results are external references. Our initial states, numerical integrator, training streams, frozen policy, learned state representation and optimization details can all affect the result.

## Dynamics and demonstration split

The physical state is \(x=(\theta,\omega)\) with zero hanging down and \(\pi\) upright. All angles are radians. The simulator holds \(u\in[-3,3]\) for 20 ms while integrating

\[
\dot\theta=\omega,
\qquad
\dot\omega=u-9.81\sin\theta .
\]

The exact condition uses two float64 RK4 substeps per command. The tangent propagates the derivatives of those same discrete stages, including the direct action term in every substep. The solver enforces bounds. Replay adds an independent adaptive RK45 check in the physical angle and velocity coordinates with relative and absolute tolerances \(10^{-10}\) and \(10^{-12}\). Wrapped angular differences and velocity differences divided by \(\sqrt{9.81}\) define the Euclidean evaluation metric.

We generate demonstrations with the [corrected expert](https://github.com/personalrobotics/CCIL/blob/d84e528/docs/experiments/pendulum-corrected-demonstrator-predeclaration.md#the-corrected-demonstrator). Write \(e=(\theta\bmod 2\pi)-\pi\). Inside \(|e|<0.1\), apply \(-20.11e-7.08\omega\). Otherwise the action is \(-\omega[\omega^2/2-9.81(1+\cos\theta)]\). Clamp the command and use exactly the stored float32 command for physical integration. Each clean or noisy episode contributes 500 frames and 499 transitions by default. Both our BC and WM train on the rows with a recorded successor, so there is no invented terminal command.

Initial states use the [CCIL reset distribution](https://github.com/personalrobotics/CCIL/blob/5a9e3c169874f876419953105fcba88cb5a3695e/correct_il/envs/pendulum_env.py#L21-L24). Angle and angular velocity are independent uniforms on \([-1,1]\) and \([-0.5,0.5]\). The default pool uses NumPy's generator seeded with `[data_seed, 7]`. To supply the historical initial conditions, set `historical_starts` to an uncompressed floating-point NumPy `.npy` matrix of shape `(100, 2)` with columns \(\theta,\omega\), ordered by original episode ID. Convert a source \((\sin\theta,\cos\theta,\omega)\) using \(\operatorname{atan2}(\sin\theta,\cos\theta)\). This replaces only the first 100 initial states. Trajectories are still regenerated with our integrator.

The first 10 IDs come from a permutation of the 100 starts with seed `[data_seed, 9]`. Permute those ten again with `data_seed`, retaining the first two for validation. With `data_seed=3321`, the ID split matches the [published record](https://github.com/personalrobotics/il-supervision-benchmarks/blob/main/docs/studies/evidence/recovery-learned/study/identity.json).

| Role | IDs |
|---|---|
| Reference, BC and first eight clean WM training episodes | 22, 37, 40, 52, 61, 77, 82, 97 |
| Held-out validation | 80, 81 |

The identity of a sampled ID only implies the historical physical start if the original initial states were supplied. Larger cohorts append the remaining training IDs in permutation order and then generate additional starts beyond ID 99. The 80-episode cohort retains the same two held-out episodes and leaves another 18 unused. The 500-episode cohort includes 402 additional starts. The BC training data, recovery anchors and clean validation split all remain fixed across the WM sweep.

## Data regimes

| WM condition | Applied actions and observations |
|---|---|
| Clean | Corrected expert on exact simulator states |
| Noise \(\sigma\) | Recompute the expert at each reached state, add independent \(N(0,\sigma^2)\) action noise, then clip to bounds |
| Random | Start each short segment at a random angle in \([-\pi,\pi]\), speed in \([-3\sqrt{9.81},3\sqrt{9.81}]\), then apply independent uniform actions in \([-3,3]\) |

Larger cohorts retain all earlier rows for each condition. All noise levels share the same standard normal draws. The noisy and random variants require simulator access beyond recorded demonstrations. The random budget is counted in blocks with the same number of real transitions as one demonstration. Its IDs refer to these blocks. The default 16-command segments restart from fresh states, with a shorter final segment where needed. In the saved data, pair `x[:,t]` and `u[:,t]` with `x_next[:,t]`. A false `valid_continuation[:,t]` marks a reset between that physical successor and the next input. Training never crosses these resets or episode boundaries.

## Learned models

For \(z=(\sin\theta,\cos\theta,\omega)\), a two-hidden-layer ReLU MLP takes \([z,u]\) and predicts the residual \(z_{t+1}-z_t\). Inputs and targets use training-only means and mean absolute deviations. All models minimize the normalized one-step squared error. The BC model separately predicts the action from \(z\) with normalized MSE and clips it at deployment. The default full-size widths are 512 for dynamics and 128 for BC. Adam uses learning rate 0.001 and weight decay \(10^{-5}\).

| WM | Additional objective |
|---|---|
| `standard` | None |
| `ccil` | Sample five Gaussian perturbations per normalized input with standard deviation 0.0003. Penalize the mean positive excess of the normalized residual difference quotient over 2, multiplied by 0.001. This follows the [published settings](https://github.com/personalrobotics/il-supervision-benchmarks/blob/main/tools/recovery_learned/stage-3.json). |
| `multistep` | Add the mean squared free-rollout error over all valid future steps \(k=2,\ldots,8\) in the batch, using the recorded actions only. Divide each coordinate error by \(k\) times its one-step residual scale before squaring. |

The network emits three raw residual components, but rollout projects the predicted angular pair onto the unit circle at each step. The physical solver uses a locally unwrapped angle and two independent state coordinates. Its Jacobian includes the derivative of \(\operatorname{atan2}\) and the raw network's input and output scales. Degenerate angular pairs fail visibly. This projection differs from CCIL's unconstrained raw residual rollout. The validation log includes mean radial deviation before projection. Training uses float32 network parameters and the frozen solver and replay models run on CPU in float64.

## Optimization budget and reproducibility

With `wm_updates=800`, each full-size learned cell uses 800 updates of 512 rows, including a partial pass through larger cohorts. Draws concatenate complete random permutations. Each cell sees 409,600 starting rows, while a longer rollout objective uses more predictions and computation per starting row. The count of distinct rows still depends on the cohort. Optimizer exposure is matched while training compute varies. With the override `{"wm_updates": null, "wm_epochs": 100}`, each cell trains for 100 complete epochs and includes any short final batches. In the eight-demo cell this also gives 800 updates but 399,200 rows. Across different counts the epoch-matched rule changes both the number of examples and the number of optimizer updates. Analyze that sensitivity separately.

BC always uses its own epoch budget. Every run takes the final scheduled checkpoint. `fit.json` reports the number of examples, actual updates, objective and validation metrics. `learning.csv` holds the full learning history. `model.pt` stores the inference weights and scalers. `resume.pt` includes the optimizer, sampler, pending permutation rows, penalty noise generator and history, bound to a digest of data and settings. The command-line fit seed is independent of `data_seed`. Repeating fit seeds alone measures variation in model fitting while keeping the same demonstrations and split.

## One-step reachability

Before interpreting the one-step solver, evaluate 6,001 evenly spaced commands on \([-3,3]\) with the exact discrete model. The saved minimum and associated command are the grid optimum, unrestricted by the velocity envelope. A witness requires success within tolerance and speed bounds for both ordinary and refined replay. A solver failure alone gives no evidence that recovery is impossible.

For \(z=(\theta,\omega/\sqrt{g})\), the ODE's Jacobian norms satisfy \(\|f_z\|_2\le\sqrt g\) and \(\|f_u\|_2=1/\sqrt g\). By bounding each RK4 stage with the triangle inequality, a substep of length \(h\) maps an action sensitivity bound \(p\) to at most
\[
R(\sqrt{g}h) p + \frac{R(\sqrt{g}h)-1}{g}, \qquad R(y)=\sum_{k=0}^4 y^k/k!.
\]
Starting at zero and using \(R(y)\le e^y\) for \(y\ge0\), two substeps give a bound no larger than \(L=\Delta t\exp(\sqrt{g}\Delta t)/\sqrt{g}\). The wrapped distance to the target is also \(L\)-Lipschitz in the command. Every legal command is within half the maximum grid spacing of a sample. Subtract \(L\) times that half-spacing and a floating-point margin from the smallest sampled error to bound the true minimum from below. A lower bound above tolerance rules out a valid one-step command even before imposing the speed envelope. Remaining cases without a witness are unresolved. This numerical test includes a rounding allowance and does not use formal interval arithmetic.
