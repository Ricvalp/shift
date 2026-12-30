"""Create small PandaPickCube demonstrations using waypoints and inverse kinematics."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from . import panda


def joint_target(m, ik, position):
    """Align the fingertips with the cube while pointing the hand down."""
    down = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    site = ik.site("gripper")
    jac = np.empty((6, m.nv))
    for _ in range(25):
        mj.mj_forward(m, ik)
        rotation = Rotation.from_matrix(down @ site.xmat.reshape(3, 3).T)
        error = np.r_[position - site.xpos, rotation.as_rotvec()]
        if np.linalg.norm(error) < 1e-6:
            break
        mj.mj_jacSite(m, ik, jac[:3], jac[3:], site.id)
        j = jac[:, :7]
        change = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), error)
        ik.qpos[:7] += np.clip(change, -0.15, 0.15)
        ik.qpos[:7] = np.clip(ik.qpos[:7], *m.jnt_range[:7].T)
    mj.mj_forward(m, ik)
    return ik.qpos[:7] + ik.qfrc_bias[:7] / m.actuator_gainprm[:7, 0]


def teacher(m, d):
    ik = mj.MjData(m)
    ik.qpos[:] = d.qpos
    box = d.qpos[9:12]
    above = joint_target(m, ik, box + [0, 0, 0.115])
    pick = joint_target(m, ik, box)
    lift = joint_target(m, ik, box + [0, 0, 0.15])
    target = joint_target(m, ik, d.mocap_pos[0])
    # Approach, descend, settle, close, lift and carry. Last column is finger opening.
    points = [
        d.ctrl.copy(),
        np.r_[above, 0.04],
        np.r_[pick, 0.04],
        np.r_[pick, 0.04],
        np.r_[pick, 0.0],
        np.r_[pick, 0.0],
        np.r_[lift, 0.0],
        np.r_[target, 0.0],
    ]
    times = [0, 36, 57, 68, 72, 81, 102, 136]
    t = np.arange(1, panda.STEPS + 1)
    return np.stack([np.interp(t, times, joint) for joint in np.array(points).T], axis=1)


def collect(count=64, seed=11, workspace="demo"):
    m = panda.model()
    rng = np.random.default_rng(seed)
    examples = []
    accepted = []
    for index in range(count):
        d = panda.reset(m, rng, workspace)
        episode = {"target": d.mocap_pos[0].copy(), "action": []}
        for key in panda.STATE_FIELDS:
            episode[key] = [getattr(d, key).copy()]
        for desired in teacher(m, d):
            episode["action"].append(panda.step(m, d, desired))
            for key in panda.STATE_FIELDS:
                episode[key].append(getattr(d, key).copy())
        if panda.scores({k: np.array([v]) for k, v in episode.items()})["at_target"]:
            examples.append(episode)
            accepted.append(index)
    if not examples:
        raise ValueError("The controller produced no successful demonstrations")
    print(f"Retained {len(examples)} of {count} scripted episodes")
    data = {key: np.array([row[key] for row in examples]) for key in examples[0]}
    return dict(data, episode=accepted, attempts=count, seed=seed, workspace=workspace)
