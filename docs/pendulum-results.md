# Inverted pendulum results for discussion

**Can we teach a policy to recover from disturbances by correcting just eight expert demonstrations?** With exact dynamics, yes on this test set. A policy trained on corrective action sequences from constrained horizontal lifting held the pendulum upright in **3,422 of 4,000 disturbed trials (85.55%)**. Continuing ordinary behavioral cloning (BC) achieved **1 of 4,000**.

**Which correction method is better?** The answer depends on which examples we allow each method to provide. Constrained lifting supplied the most corrections and produced the strongest policy when each method used all its successful corrections. Shooting produced the strongest policy when all methods had to correct the same starts. This distinction is the main open question.

## Setup

We adapted the CCIL pendulum study locally. The pendulum obeys $\ddot\theta=u-9.81\sin\theta$, with zero pointing down and $\pi$ upright. Commands last 20 ms and torque is limited to ±3 unless stated otherwise. The expert uses energy shaping for swing-up and switches to linear feedback within 0.1 rad of upright.

Initial angle and angular velocity were sampled independently and uniformly from [−1, 1] rad and [−0.5, 0.5] rad/s. From 100 generated trajectories we selected ten with a fixed seed, eight for training (3,992 transitions) and two for validation. The final policy test used fresh resets.

## 1. Can a correction return to the demonstration?

We disturbed 50 states from the training trajectories at four radii in two directions each, giving **400 related starts**. Distance combines wrapped angle and angular velocity divided by $\sqrt{9.81}$ in a Euclidean norm. Radii were 0.5, 1, 2 and 4 times $\tau\approx0.11436$, the 95th percentile distance from validation states to their nearest training states.

For each start, the teacher seeks a sequence of $B$ torques that reaches the expert state **at the end of those same $B$ steps**. Recovery requires legal torques, speed at most 9.396 rad/s and endpoint distance at most $0.1\tau\approx0.01144$ under both RK4 simulation and an independent RK45 replay. At each horizon we audit the first candidate that passes these checks in the teacher's model.

- **Horizontal lifting** (ReCHUNK in our logs) gradually moves the initial state from the demonstration to the disturbed state. At each increment it minimizes the local change in the state and action trajectory while preserving the endpoint. The original solver rejects paths that leave the torque bounds. The constrained version incorporates those bounds into each update and nonlinear repair.
- **Direct projection** optimizes the whole bounded trajectory against the demonstration in one constrained optimization problem.
- **Shooting** adjusts the torques to reduce terminal error using bounded Levenberg–Marquardt optimization with eight restarts. This is our CCIL-inspired implementation. The geometric methods target a stricter endpoint equality on the same angular winding. The physical acceptance test is common to all methods.

### Exact dynamics, ±3 torque

Each entry counts starts out of 400. A correction is **useful** if it passes physical replay and increases time within ±8° of upright versus BC alone. We execute the entire correction, then return control to the same frozen BC for the remaining time. “Any” looks back across horizons. “First” selects the shortest model-valid horizon before observing its physical benefit.

| Teacher | Recovered at any horizon | Recovered at 64 steps | Useful at any horizon | Improved with first valid horizon |
|---|---:|---:|---:|---:|
| Replay original torques | 0 | 0 | 0 | 0 |
| Original lift | 187 | 180 | 180 | 171 |
| Lift with action-only metric | 193 | 186 | 186 | 177 |
| Direct projection | 252 | 208 | 236 | 215 |
| Shooting | 259 | 245 | 243 | 224 |
| **Constrained lift** | **279** | **279** | **263** | **242** |

For horizons of 1, 2, 4, 8, 16, 32 and 64 steps, constrained lifting recovered **0, 0, 1, 18, 110, 219 and 279** starts respectively. Under the first-valid rule it improved upright time on 242 starts, reduced it on 26 and tied on 132, including fallbacks. The mean gain over all 400 was **0.60 seconds**. This measures time upright. Sustained stabilization is tested separately below.

### Why the torque bound mattered

The expert used exactly ±3 on 877 of 3,992 commands (22%). Once a torque is at its limit, even a tiny outward update violates the constraint. Shrinking the step cannot change its direction. At 64 steps the original lift pointed outward on 114/400 starts, even though all 400 admitted a locally feasible direction.

Across 400 starts and six multi-step horizons, the original lift failed on bounds in 2,023 of 2,400 attempts. An independent numerical search found feasible solutions to the same fixed-winding equality in 250 of those failures. Constrained lifting recovered all 250 and retained all 377 original successes. Under the broader physical tolerance, the independent search found solutions for 281 starts, numerically excluded 39 and left 80 unresolved. We cannot claim global optimality.

Raising only the corrective torque limit to ±4 increased constrained recovery from **279 to 357** starts and useful recoveries from **263 to 309**. Keeping corrections at ±3 and collecting demonstrations at ±2.5 yielded **312** recoveries and **270** useful ones. That comparison also changes the expert trajectories and the fitted BC.

### What happened with learned dynamics?

We trained a two-hidden-layer residual network (512 ReLU units per layer) with a local continuity penalty on the eight demonstrations. Mean absolute angle error on expert validation data was 0.00031 rad after one step and 0.0276 rad after 64 steps. Physical recovery at any horizon fell from **187 to 1** starts for original lifting, **259 to 20** for shooting and **252 to 0** for direct projection.

Only the exact model and this one learned condition were completed in the original sweep. Constrained lifting with learned dynamics remains untested. All policy results below use corrections generated with exact physics.

## 2. Why did ordinary BC fail?

The archived BC reached the upright region on 64/64 clean diagnostic resets but held it throughout the final two seconds on 0/64. It also failed all 25 near-upright balance probes. Increasing training from 800 to 3,200 updates yielded 0/192 clean holds and 3/1,536 disturbed holds across three fit seeds.

The demonstrations contained 2,338 states within 0.1 rad of upright and at speeds up to 0.5 rad/s. **Zero were moving away from upright.** Angle error and velocity had correlation −0.996 there. The corrective trajectories supplied many examples of departures from upright. This suggests a gap in feedback training data, although we have yet to isolate its causal contribution.

## 3. Can the trained policy stabilize the pendulum on its own?

We trained deterministic BC networks with two 128-unit ReLU hidden layers and mean squared error loss. The inputs were $(\sin\theta,\cos\theta,\omega)$. These experiments used 64-step corrections (1.28 s) selected by physical recovery alone, without filtering on upright-time gains. The separate flow-matching website demo is outside this comparison.

- **1C, single action.** Each correction supplies 64 state–torque pairs. The policy observes and acts every step.
- **1D, action chunk.** Each correction supplies one disturbed start and a 64-torque target. The policy executes four commands before observing again and replanning.

For each architecture and seed, every variant started from the same 800-update BC checkpoint. Each received 400 additional Adam updates, with 256 shared clean examples and 256 examples from the chosen training condition per batch. At test time the policy acts autonomously without a teacher or optimizer.

**Final hold** requires every one of the last 100 pre-action states (two seconds) to lie within ±8° of upright. We used 100 new resets, with four disturbances each at steps 100 and 350 of the expert trajectory. Each branch ends at step 500. The same 800 disturbed branches were evaluated for five fit seeds, giving **4,000 paired observations per entry**.

**Natural** training uses all accepted 64-step corrections from each teacher. **Matched** training uses the 150 starts accepted by all four. Intermediate states can still differ in 1C. Testing is identical across columns.

| Teacher | Natural training starts | 1C natural hold | 1D natural hold | 1C matched hold | 1D matched hold |
|---|---:|---:|---:|---:|---:|
| Direct projection | 208 | 55.100% | 70.850% | 72.400% | 78.825% |
| Original lift | 180 | 78.525% | 82.850% | 72.325% | 78.725% |
| Shooting | 245 | 81.025% | 83.825% | **80.325%** | **82.875%** |
| Constrained lift | 279 | **83.625%** | **85.550%** | 72.325% | 78.850% |

Continuing clean BC yielded 0/4,000 holds in 1C and 1/4,000 in 1D. Repeating the corresponding clean windows or pairing the corrected states with the original expert commands gave at most 1/4,000 in any condition. On clean resets both natural constrained-lift policies held on 500/500 trials, versus 0/500 for continued BC.

The expert held on 74% of disturbed branches. The natural 1D constrained and shooting policies and the expert all held on 100% of early disturbances. Their late hold rates were **71.10%, 67.65% and 48.00%** respectively. A late start leaves just one second to enter the band before the mandatory two-second hold. This deadline matters when interpreting the apparent advantage over the expert.

## Interpretation and questions for discussion

The 1D constrained-lift advantage over shooting was **+1.725 percentage points** with natural training (exploratory 95% interval +0.925 to +2.600) and **−4.025 points** with matched training (−5.125 to −2.950). The ranking reversed in all five seeds for both architectures. Intervals use 2,000 paired resamples of fit seeds and whole reset episodes. All fits share one demonstration set. The 4,000 observations are correlated, and intervals are unadjusted for multiple comparisons.

The evidence supports corrective augmentation under exact dynamics. Natural training mixes the number of examples, which states are covered and which torques are supplied. Matching selects a subset that all methods can solve. Neither comparison isolates the intrinsic quality of the labels. Changing from 1C to 1D also changes supervision and replanning frequency together.

1. How should we separate coverage from label quality using equal-size subsamples, pairwise matching and independent demonstration sets?
2. Would executing one versus four actions from the same fitted 64-action policy explain the apparent benefit of chunking?
3. Which tests of long-horizon prediction and action sensitivity should a learned model pass before we repeat the policy study?
