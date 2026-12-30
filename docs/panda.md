# PandaPickCube · Flow matching baseline

This implements the policy-training part of Experiment 3. It uses native MuJoCo on CPU with the [MuJoCo Playground PandaPickCube scene and control rule](https://github.com/google-deepmind/mujoco_playground/blob/e050fd87b8aefac7dbfd3b725c543c01fe04c5d0/rss2025/mujoco_playground/_src/manipulation/franka_emika_panda/pick.py). The observation, controller, training data and success measures are local choices for a compact demonstration. Differentiable physics and corrective post-training remain future work.

## Workstation

From the repository root, create a separate environment. If it already exists, activate it and check the requirements.

```bash
uv venv --python 3.11.11 --seed .venv-panda
source .venv-panda/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r experiments/panda/requirements.txt pytest==8.3.5
python -m pip check
python -m experiments.panda --help
```

The packaging tests inspect paths and the archive. The second test file also loads MuJoCo and replays recorded transitions.

```bash
python -m pytest -q tests/test_panda_packaging.py scientific_checks/test_panda.py -rs
```

## Train and evaluate

Each command writes to a new directory. Training uses the bundled demonstrations, saves the final checkpoint and runs the learned policy from 16 fresh resets. The evaluation command below reuses those weights on another 16 resets.

```bash
source .venv-panda/bin/activate
export MUJOCO_GL=egl
python -m experiments.panda train --out runs/panda-base --video
cat runs/panda-base/scores.json
python -m experiments.panda evaluate --checkpoint runs/panda-base/policy.pt \
  --eval-seed 101 --out runs/panda-eval --video
```

For software rendering on a headless Linux machine with `libosmesa6`, set `MUJOCO_GL=osmesa` before starting Python. Omit `--video` to skip rendering. Playback shows the first evaluation, with a pause on the last frame. The native simulator renders only the recorded poses. It never uses the scripted controller during policy evaluation.

The CLI writes `run.json`, `metrics.jsonl`, `paths.npz`, `scores.json`, optional `panda.gif`, and a checksum receipt in `DONE.json`. Training also writes `loss.npy` and `policy.pt`. The latter contains weights, normalization buffers and input hashes. To evaluate weights from another dataset, supply the original `--data` again. A mismatched archive or scene is rejected.

W&B is opt-in. Install with `python -m pip install -r requirements-wandb.txt`, log in, set `export WANDB_PROJECT=shift`, and add `--wandb online` or `--wandb offline` to the training or evaluation command. Training logs the loss in blocks of 100 updates after fitting. Both stages log evaluation metrics and the first movie when requested. The independent website notebooks keep everything local.

## Demonstrations and reset ranges

The [scene archive](../experiments/panda/data/scene.zip) holds the three Playground XML files, the [pinned Menagerie robot](https://github.com/google-deepmind/mujoco_menagerie/tree/1b86ece576591213e2b666ebf59508454200ca97/franka_emika_panda), its 67 meshes, provenance and licenses. No runtime download is needed.

[collect.py](../experiments/panda/collect.py) computes grasp and transport waypoints from cube and target positions. Damped inverse kinematics aligns the gripper with the cube. Joint targets include a static gravity correction. Linear interpolation and a timed gripper closure drive the model through free motion, contact, lift and transport. All 64 attempts in the included dataset reached the target. For other collections, check the reported retention rate. The archive records attempted count, retained episode indices, workspace and seed.

```bash
python -m experiments.panda collect --seed 11 --episodes 64 --out runs/panda-data
python -m experiments.panda train --data runs/panda-data/panda.npz \
  --seed 42 --steps 4000 --eval-seed 100 --out runs/panda-refit
```

Cube and target positions are sampled independently and uniformly. The cube starts at height 0.03 m. All resets use the home arm configuration and identity cube and target orientations.

| Workspace | Both x ranges (m) | Both y ranges (m) | Target z (m) |
|---|---|---|---|
| `demo` | 0.53 to 0.65 | −0.09 to 0.09 | 0.23 to 0.32 |
| `playground` | 0.50 to 0.90 | −0.20 to 0.20 | 0.23 to 0.43 |

Use `--workspace playground` on both collection and training to change both distributions. On training and evaluation, this flag controls the evaluation resets only. The input file determines the training distribution. Training on successful demonstrations can bias the distribution toward reachable examples. Evaluation keeps all reset cases, including out-of-bounds failures. The wider range has no verified performance claim. The demo scores do not estimate the official Playground reward.

## What the policy learns

- Each 20 ms command uses four 5 ms substeps. An episode lasts 150 commands. The predicted absolute setpoint becomes a normalized action via `clip((desired - ctrl) / 0.04, -1, 1)`. The actuator range clamps `ctrl + 0.04 * action` again. The stored `action[t]` is the normalized command before this second clamp. The supervised label `ctrl[t+1]` is the actual absolute setpoint. Every state array includes the initial and final states.
- The policy observes the measured cube XYZ, initial cube XY, target XYZ and a normalized episode clock with two Fourier harmonics. It predicts eight sets of seven joint targets and one finger target. It observes again after four commands. Only complete windows within one episode enter training, giving 143 windows per demonstration. At the final two queries, steps 144 and 148, the clock extends slightly beyond the last supervised window start at 142. Only the remaining commands execute.
- [flow.py](../experiments/panda/flow.py) fits a conditional velocity MLP to straight lines between Gaussian noise and normalized action sequences. Adam uses 4,000 updates with batch size 256, learning rate 0.001, initialization seed 42 and independent sampling seed 1 by default. Inference integrates from fresh Gaussian noise with 12 Euler steps. This lightweight baseline and the existing Push-T transformer can evolve independently.
- A lift requires cube center height greater than 10 cm at some point. Delivery requires final Euclidean center error below 4 cm. Both require all cube coordinates within ±1 m and nonnegative height throughout. Mean final distance includes every episode. A successful delivery does not certify orientation or a sustained grasp.

## Future differentiable teacher

The [simulator module](../experiments/panda/panda.py) exposes `model`, `reset`, `step`, `observe` and `restore`. Both archives carry `qpos`, `qvel`, `ctrl`, `qacc_warmstart` and the target. Time is the step number times 20 ms. The model has no extra actuator activation state. Preserve the initial cube location and clock when constructing a student input from a restored state.

For step 6, initialize a separate MJX backend explicitly with `impl="jax"`. First audit full 20 ms transitions and directional derivatives in approach, finger closure and sustained grasp. Rebuild expert anchors under that backend. Check actuator bounds, rank, endpoint feasibility and replay fidelity before introducing corrective labels. Freeze a single-reference policy and compare training arms on paired handoffs, including actual two-finger contact and drops. This pilot does not establish backend agreement.

## Updating the deployment copy

The independent repository has its own Git history and Python environment. The main project never imports it. Update selected files manually, review the differences and execute both notebooks in a separate clean environment. The website version removes research orchestration, the wider reset range and auxiliary trajectory logging. It includes a step 6 placeholder. The deployment pendulum module uses eight existing demonstrations and a compact endpoint solver with torque projection. The full research solver stays here.
