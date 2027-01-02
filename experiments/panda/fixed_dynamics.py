"""Restrict one finite Panda rollout to a prescribed gripper schedule."""

import numpy as np


class ScheduledArm:
    """Expose seven arm inputs while propagating the original 53-state dynamics.

    The prefix and correction each get their own schedule. The local index
    is supplied explicitly to a shooting step so every trial and restart
    begins at the same finger command.
    """

    def __init__(self, dyn, finger):
        self.dyn = dyn
        self.scale = dyn.scale
        self.limit = dyn.limit
        self.finger = np.array(finger, dtype=np.float64, copy=True)
        if (
            self.finger.ndim != 1
            or not self.finger.size
            or not np.all(np.abs(self.finger) <= self.limit)
        ):
            raise ValueError("Expected a nonempty vector of bounded finger commands")
        self.finger.setflags(write=False)

    def expand(self, arm):
        if np.shape(arm) != (len(self.finger), 7):
            raise ValueError("Expected seven arm commands for each scheduled finger command")
        return np.column_stack((arm, self.finger))

    def path(self, x, arm):
        return self.dyn.path(x, self.expand(arm))

    def jac(self, states, arm):
        # A is the complete state derivative, including finger dynamics,
        # servos, warm start and all coupling through contact. Only the
        # input map loses the column of the fixed channel.
        A, B = self.dyn.jac(states, self.expand(arm))
        return A, B[:, :, :7]

    def step_at(self, t, x, command):
        if not 0 <= t < len(self.finger) or np.shape(command) != (7,):
            raise ValueError("Expected a scheduled arm command and a valid local step")
        return self.dyn.step(x, np.r_[command, self.finger[t]])
