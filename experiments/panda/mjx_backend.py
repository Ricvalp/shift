"""Differentiable 20 ms PandaPickCube dynamics on the native scene, via MJX/JAX.

The state packs 15 position coordinates (the cube quaternion uses a rotation
vector in a fixed local chart), 15 velocities, eight *absolute* servo targets,
and 15 solver warm-start accelerations. Inputs are eight normalized increments.
All dynamics and derivatives are in physical units. Only residuals are scaled.
"""

import numpy as np

_POSE_SCALE = np.r_[np.ones(7), 0.04, 0.04, 0.1, 0.1, 0.1, np.ones(3)]


def _product(a, b, xp):
    """Scalar-first quaternion product."""
    return xp.concatenate(
        (
            a[:1] * b[:1] - xp.dot(a[1:], b[1:]),
            a[0] * b[1:] + b[0] * a[1:] + xp.cross(a[1:], b[1:]),
        )
    )


def _exp(v, xp):
    # Keep both branches differentiable at zero, even under batched JVPs.
    r2 = xp.dot(v, v)
    small = r2 < 1e-8
    r = xp.sqrt(xp.where(small, 1.0, r2))
    w = xp.where(small, 1.0 - r2 / 8 + r2**2 / 384, xp.cos(r / 2))
    f = xp.where(small, 0.5 - r2 / 48 + r2**2 / 3840, xp.sin(r / 2) / r)
    return xp.concatenate((w[None], f * v))


def _log(q, xp):
    q = q / xp.linalg.norm(q)
    q = xp.where(q[0] < 0, -q, q)
    r2 = xp.dot(q[1:], q[1:])
    small = r2 < 1e-8
    r = xp.sqrt(xp.where(small, 1.0, r2))
    f = xp.where(small, 2.0 + r2 / 3 + 3 * r2**2 / 20, 2 * xp.arctan2(r, q[0]) / r)
    return f * q[1:]


def _check(x):
    if x.ndim not in (1, 2) or x.shape[-1] != 53:
        raise ValueError("Expected 53 local Panda state coordinates")
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite Panda state")
    rot = x[..., 12:15]
    if np.any(np.linalg.norm(rot, axis=-1) >= np.pi - 1e-6):
        raise FloatingPointError("Cube rotation at chart cut")
    if x.ndim == 2 and np.any(np.linalg.norm(np.diff(rot, axis=0), axis=-1) >= np.pi):
        raise FloatingPointError("Cube rotation crossed chart cut")
    return x


def _state(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (53,):
        raise ValueError("Expected a single Panda state")
    return _check(x)


def _commands(u):
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 8:
        raise ValueError("Expected commands of shape (T, 8)")
    if not np.isfinite(u).all():
        raise FloatingPointError("Nonfinite Panda commands")
    return u


def _compile(m):
    # Keep these heavy, optional imports out of the native-only entry points.
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from mujoco import mjx

    mm = mjx.put_model(m, impl="jax")
    template = mjx.make_data(mm, impl="jax")
    cube = m.geom("box").id
    pads = jnp.array([m.geom(side + "_finger_pad").id for side in ("left", "right")])
    low, high = jnp.asarray(m.actuator_ctrlrange).T

    def transition(x, u, ref):
        # The clipped-control JVP uses JAX's midpoint derivative at exact ties.
        ctrl = jnp.clip(x[30:38] + 0.04 * jnp.clip(u, -1.0, 1.0), low, high)
        qpos = jnp.concatenate((x[:12], _product(ref, _exp(x[12:15], jnp), jnp)))

        def substep(carry, _):
            # No activation, time-dependent dynamics or external forces in
            # this scene. The mocap goal is visual and has no collisions.
            pos, vel, warm = carry
            d = template.replace(qpos=pos, qvel=vel, qacc_warmstart=warm, ctrl=ctrl)
            d = mjx.step(mm, d)
            # mjx.step's contacts refer to the state before integration.
            c = d._impl.contact
            a, b = c.geom.T
            other = jnp.where(a == cube, b, jnp.where(b == cube, a, -1))
            active = (c.dist < c.includemargin)[:, None] & (other[:, None] == pads)
            return (d.qpos, d.qvel, d.qacc_warmstart), jnp.any(active, axis=0)

        (pos, vel, warm), contacts = jax.lax.scan(substep, (qpos, x[15:30], x[38:]), None, length=4)
        inv = ref * jnp.array([1.0, -1.0, -1.0, -1.0])
        rot = _log(_product(inv, pos[12:], jnp), jnp)
        return jnp.concatenate((pos[:12], rot, vel, ctrl, warm)), contacts

    def differentiable(x, u, ref):
        return transition(x, u, ref)[0]

    # Compile a single control interval so K, B and the number of proposals
    # never enter the compilation key.
    return jax.jit(transition), jax.jit(jax.jacfwd(differentiable, (0, 1)))


class Chart:
    """Coordinates shared by native scoring and differentiable dynamics."""

    scale = np.r_[_POSE_SCALE, _POSE_SCALE, _POSE_SCALE[:8], 50 * _POSE_SCALE]
    limit = 1.0

    def __init__(self, m, initial_native_data):
        if (m.nq, m.nv, m.nu, m.na, m.opt.timestep) != (16, 15, 8, 0, 0.005):
            raise ValueError("Expected the bundled PandaPickCube model")
        self.ref = np.array(initial_native_data.qpos[12:], dtype=np.float64)
        if not np.isclose(np.linalg.norm(self.ref), 1.0, atol=1e-6, rtol=0):
            raise ValueError("Expected a unit reference quaternion")
        self.ref /= np.linalg.norm(self.ref)
        self.bounds = m.actuator_ctrlrange.copy()

    def encode(self, native_data):
        d = native_data
        if np.any(d.qfrc_applied) or np.any(d.xfrc_applied):
            raise ValueError("Panda rollout assumes no sustained external forces")
        if not np.isclose(np.linalg.norm(d.qpos[12:]), 1.0, atol=1e-6, rtol=0):
            raise ValueError("Expected a unit cube quaternion")
        inv = self.ref * [1.0, -1.0, -1.0, -1.0]
        rot = _log(_product(inv, d.qpos[12:], np), np)
        return _check(np.r_[d.qpos[:12], rot, d.qvel, d.ctrl, d.qacc_warmstart])

    def decode(self, x):
        x = _state(x)
        quat = _product(self.ref, _exp(x[12:15], np), np)
        return dict(
            qpos=np.r_[x[:12], quat],
            qvel=x[15:30].copy(),
            ctrl=x[30:38].copy(),
            qacc_warmstart=x[38:].copy(),
        )

    def residual(self, a, b):
        return (np.asarray(a) - np.asarray(b)) / self.scale

    def distance(self, a, b):
        return np.linalg.norm(self.residual(a, b), axis=-1)


class Dynamics(Chart):
    """Reusable MJX model and fixed chart for one Panda scene."""

    def __init__(self, m, initial_native_data):
        super().__init__(m, initial_native_data)
        self._step, self._jac = _compile(m)

    def trace(self, x, u):
        """Return states including x and (T,4,2) left/right pad contact bits."""
        states = [_state(x)]
        contacts = []
        for cmd in _commands(u):
            nxt, mask = self._step(states[-1], cmd, self.ref)
            states.append(nxt)
            contacts.append(mask)
        return _check(np.asarray(states)), np.asarray(contacts, dtype=bool).reshape(-1, 4, 2)

    def path(self, x, u):
        return self.trace(x, u)[0]

    def contacts(self, x, u):
        return self.trace(x, u)[1]

    def step(self, x, u):
        return self.path(x, np.asarray(u)[None])[1]

    def saturation(self, x, u):
        """Signed clipping status of normalized and accumulated controls."""
        ctrl = _state(x)[30:38]
        low, high = self.bounds.T
        flags = []
        for cmd in _commands(u):
            target = ctrl + 0.04 * np.clip(cmd, -1.0, 1.0)
            ctrl = np.clip(target, low, high)
            flags.append(
                [np.where(cmd <= -1, -1, cmd >= 1), np.where(target <= low, -1, target >= high)]
            )
        return np.asarray(flags, dtype=np.int8).reshape(-1, 2, 8)

    def jac(self, states, u):
        """Per-command Jacobians at supplied pre-action states, optionally plus endpoint.

        XLA can fuse a Jacobian and primal differently from a primal alone.
        Anchoring each derivative at the recorded primal prevents accumulated
        roundoff from changing the contact sequence used for linearization.
        """
        states = _check(np.asarray(states, dtype=np.float64))
        u = _commands(u)
        if states.ndim != 2 or len(states) not in (len(u), len(u) + 1):
            raise ValueError("Expected one pre-action state per command")
        As, Bs = [], []
        for point, cmd in zip(states[: len(u)], u, strict=True):
            a, b = self._jac(point, cmd, self.ref)
            As.append(a)
            Bs.append(b)
        A = np.asarray(As).reshape(-1, 53, 53)
        B = np.asarray(Bs).reshape(-1, 53, 8)
        if not (np.isfinite(A).all() and np.isfinite(B).all()):
            raise FloatingPointError("Nonfinite MJX forward derivative")
        return A, B

    def linearize(self, x, u, dx=None):
        """Return path, all causal action sensitivities, and transport of dx."""
        states = self.path(x, u)
        A, B = self.jac(states, u)
        J = np.zeros((len(states), 53, len(u) * 8))
        tangent = np.zeros_like(states)
        if dx is not None:
            if np.shape(dx) != (53,) or not np.isfinite(dx).all():
                raise ValueError("Expected one finite initial state direction")
            tangent[0] = dx
        for j, (a, b) in enumerate(zip(A, B, strict=True)):
            tangent[j + 1] = a @ tangent[j]
            J[j + 1] = a @ J[j]
            J[j + 1, :, 8 * j : 8 * (j + 1)] = b
        if not (np.isfinite(J).all() and np.isfinite(tangent).all()):
            raise FloatingPointError("Nonfinite Panda trajectory derivative")
        return states, J, tangent
