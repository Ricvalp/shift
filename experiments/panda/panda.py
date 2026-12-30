"""PandaPickCube with the MuJoCo Playground scene and a native CPU simulator."""

from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np
import torch

DATA = Path(__file__).parent / "data"
STEPS = 150
HORIZON = 8
EXECUTE = 4
STATE_FIELDS = ("qpos", "qvel", "ctrl", "qacc_warmstart")


def model():
    with ZipFile(DATA / "scene.zip") as scene:
        assets = {name: scene.read(name) for name in scene.namelist()}
    return mj.MjModel.from_xml_string(assets.pop("mjx_single_cube.xml").decode(), assets)


def reset(m, rng, workspace="demo"):
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    if workspace == "demo":
        # A compact, reachable subset for a small teaching dataset.
        d.qpos[9:11] = rng.uniform([0.53, -0.09], [0.65, 0.09])
        d.mocap_pos[0] = rng.uniform([0.53, -0.09, 0.23], [0.65, 0.09, 0.32])
    elif workspace == "playground":
        d.qpos[9:11] = rng.uniform([0.5, -0.2], [0.9, 0.2])
        d.mocap_pos[0] = rng.uniform([0.5, -0.2, 0.23], [0.9, 0.2, 0.43])
    else:
        raise ValueError(f"Unknown workspace {workspace}")
    mj.mj_forward(m, d)
    return d


def step(m, d, desired):
    """Convert absolute joint targets into bounded Playground actions."""
    action = np.clip((desired - d.ctrl) / 0.04, -1, 1)
    d.ctrl[:] = np.clip(d.ctrl + 0.04 * action, *m.actuator_ctrlrange.T)
    mj.mj_step(m, d, nstep=4)
    mj.mj_forward(m, d)
    return action


def restore(m, paths, episode, t):
    """Reconstruct a pre-action state, including servo targets and solver history."""
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    d.time = 4 * m.opt.timestep * t
    d.mocap_pos[0] = paths["target"][episode]
    for key in STATE_FIELDS:
        getattr(d, key)[:] = paths[key][episode, t]
    mj.mj_forward(m, d)
    return d


def observe(t, cube, start, target):
    """The input is the measured cube XYZ, initial XY, goal and an episode clock."""
    phase = np.broadcast_to(np.asarray(t) / STEPS, cube.shape[:-1])
    angle = 2 * np.pi * phase
    clock = np.stack(
        [phase, np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], axis=-1
    )
    return np.concatenate([cube, start[..., :2], target, clock], axis=-1)


def windows(demos):
    """ctrl[t+1] is the setpoint applied during the transition out of state t."""
    cube = demos["qpos"][:, :, 9:12]
    length = STEPS - HORIZON + 1
    start = np.broadcast_to(cube[:, :1], (len(cube), length, 3))
    goal = np.broadcast_to(demos["target"][:, None], start.shape)
    obs = observe(np.arange(length), cube[:, :length], start, goal)
    chunks = np.lib.stride_tricks.sliding_window_view(demos["ctrl"][:, 1:], HORIZON, axis=1)
    # A single episode can retain the read-only, overlapping window view after reshape.
    labels = chunks.swapaxes(2, 3).copy().reshape(-1, HORIZON, 8)
    return obs.reshape(-1, obs.shape[-1]), labels


def evaluate(policy, count=16, seed=100, workspace="demo"):
    m = model()
    rng = np.random.default_rng(seed)
    noise = torch.Generator().manual_seed(seed)
    robots = [reset(m, rng, workspace) for _ in range(count)]
    targets = np.array([d.mocap_pos[0] for d in robots])
    starts = np.array([d.qpos[9:12] for d in robots])
    paths = {"target": targets}
    for key in STATE_FIELDS:
        paths[key] = np.empty((count, STEPS + 1, len(getattr(robots[0], key))))
    paths["action"] = np.empty((count, STEPS, m.nu))
    for t in range(STEPS + 1):
        for key in STATE_FIELDS:
            paths[key][:, t] = [getattr(d, key) for d in robots]
        if t == STEPS:
            break
        if t % EXECUTE == 0:
            inputs = observe(t, paths["qpos"][:, t, 9:12], starts, targets)
            chunks = policy.sample(inputs, noise)
        for i, d in enumerate(robots):
            paths["action"][i, t] = step(m, d, chunks[i, t % EXECUTE])
    return paths


def scores(paths):
    box = paths["qpos"][:, :, 9:12]
    error = np.linalg.norm(box[:, -1] - paths["target"], axis=-1)
    in_bounds = (np.abs(box) <= 1).all(axis=(1, 2)) & (box[:, :, 2] >= 0).all(axis=1)
    lifted = (box[:, :, 2] > 0.1).any(axis=1)
    return {
        "lifted": float((lifted & in_bounds).mean()),
        "at_target": float(((error < 0.04) & in_bounds).mean()),
        "final_error_cm": float(100 * error.mean()),
    }


def animate(paths, filename, episode=0):
    """Render a recorded rollout with the same clock as the simulator."""
    from PIL import Image

    m = model()
    d = mj.MjData(m)
    d.mocap_pos[0] = paths["target"][episode]
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.38, 0, 0.30]
    camera.distance, camera.azimuth, camera.elevation = 1.36, 120, -22
    m.vis.quality.shadowsize = 1024
    m.light_pos[0] = [0.4, -1, 1]
    m.light_dir[0] = [0, 0.5, -1]
    m.light_castshadow[1] = False
    m.light_diffuse[:] = [[0.2] * 3, [0.43] * 3]
    m.vis.headlight.ambient[:] = 0.32
    m.vis.headlight.diffuse[:] = 0.42
    m.mat("groundplane").rgba[:] = [0.78, 0.82, 0.86, 1]
    m.geom("box").rgba[:] = [0.01, 0.71, 0.58, 1]
    m.geom_rgba[m.body("mocap_target").geomadr[0]] = [1, 0.27, 0.03, 0.45]

    frames = []
    with mj.Renderer(m, height=400, width=560) as renderer:
        for pose in paths["qpos"][episode, ::2]:
            d.qpos[:] = pose
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=camera)
            frames.append(Image.fromarray(renderer.render()))
    frames[0].save(
        filename,
        save_all=True,
        append_images=frames[1:],
        duration=[40] * (len(frames) - 1) + [700],
        loop=0,
    )
