"""Quadrotor dynamics in state order [position, velocity, thrust, roll, pitch, yaw]."""

import numpy as np

from .tracking import TrackingEnv

GRAVITY = 9.81
MAX_TILT = np.pi / 3.0


class QuadrotorEnv(TrackingEnv):
    # x: [px, py, pz, vx, vy, vz, thrust, roll, pitch, yaw]
    x_bounds = (
        (-30.0, -30.0, 0.15, -1.5, -1.5, -1.5, 0.5 * GRAVITY, -MAX_TILT, -MAX_TILT, -MAX_TILT),
        (30.0, 30.0, 30.0, 1.5, 1.5, 1.5, 2.0 * GRAVITY, MAX_TILT, MAX_TILT, MAX_TILT),
    )
    xref_bounds = (
        (-15.0, -15.0, 7.6125, -0.75, -0.75, -0.75, 0.875 * GRAVITY, -MAX_TILT / 2, -MAX_TILT / 2, -MAX_TILT / 2),
        (15.0, 15.0, 22.5375, 0.75, 0.75, 0.75, 1.625 * GRAVITY, MAX_TILT / 2, MAX_TILT / 2, MAX_TILT / 2),
    )
    reference_excitation = 0.005

    # u: [thrust_rate, roll_rate, pitch_rate, yaw_rate]
    u_bounds = ((-20.0, -1.5, -1.5, -1.0), (20.0, 1.5, 1.5, 1.0))
    uref_bounds = ((-10.0, -0.75, -0.75, -0.5), (10.0, 0.75, 0.75, 0.5))

    angle_indices = (7, 8, 9)
    gust_bounds = (
        (0.0, 0.0, 0.0, -0.2, -0.2, -0.2, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0),
    )

    dt, duration = 0.025, 10.0
    failure_penalty = 10.0

    def initial_pair(self):
        # Sample a reference trajectory and an initial agent state
        xref_0 = self.np_random.uniform(
            [-5.0, -5.0, 9.0, -0.2, -0.2, -0.2, GRAVITY, 0.0, 0.0, 0.0],
            [5.0, 5.0, 12.0, 0.2, 0.2, 0.2, GRAVITY, 0.0, 0.0, 0.0],
        )
        limit = np.array([0.15, 0.15, 0.3, 0.15, 0.2, 0.3, 0.3, 0.15, 0.15, 0.5])
        return xref_0, xref_0 + self.np_random.uniform(-limit, limit)

    def dynamics(self, state, u):
        # x_dot = f(x) + B(x)U
        thrust, roll, pitch = state[6:9]
        acceleration = [
            -thrust * np.sin(pitch),
            thrust * np.cos(pitch) * np.sin(roll),
            thrust * np.cos(pitch) * np.cos(roll) - GRAVITY,
        ]
        return np.concatenate((state[3:6], acceleration, u))

    def failed(self, state):
        return (state[..., 2] <= self.x_bounds[0][2]) | (
            np.cos(state[..., 7]) * np.cos(state[..., 8]) < np.cos(MAX_TILT)
        )
