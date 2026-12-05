"""Quadrotor dynamics in state order [position, velocity, thrust, roll, pitch, yaw]."""

import numpy as np

from .tracking import TrackingEnv

GRAVITY = 9.81
MAX_TILT = np.pi / 3.0


class QuadrotorEnv(TrackingEnv):
    # x: [px, py, pz, vx, vy, vz, thrust, roll, pitch, yaw]
    x_bounds = (
        (-30.0, -30.0, 0.0, -1.5, -1.5, -1.5, 0.5 * GRAVITY, -MAX_TILT, -MAX_TILT, -MAX_TILT),
        (30.0, 30.0, 30.0, 1.5, 1.5, 1.5, 2.0 * GRAVITY, MAX_TILT, MAX_TILT, MAX_TILT),
    )
    xref_bounds = (
        (-10.0, -10.0, 10.0, -0.75, -0.75, -0.5, 0.875 * GRAVITY, -MAX_TILT / 3, -MAX_TILT / 3, -MAX_TILT / 3),
        (10.0, 10.0, 20.0, 0.75, 0.75, 0.5, 1.325 * GRAVITY, MAX_TILT / 3, MAX_TILT / 3, MAX_TILT / 3),
    )
    error_bounds = (
        (-5.0, -5.0, -5.0, -0.5, -0.5, -0.5, -0.3 * GRAVITY, -MAX_TILT / 3, -MAX_TILT / 3, -MAX_TILT / 3),
        (5.0, 5.0, 5.0, 0.5, 0.5, 0.5, 0.3 * GRAVITY, MAX_TILT / 3, MAX_TILT / 3, MAX_TILT / 3),
    )
    reference_excitation = 0.005

    # u: [thrust_rate, roll_rate, pitch_rate, yaw_rate]
    u_bounds = ((-20.0, -1.5, -1.5, -1.0), (20.0, 1.5, 1.5, 1.0))
    uref_bounds = ((-10.0, -0.75, -0.75, -0.5), (10.0, 0.75, 0.75, 0.5))
    # Discrete LQR for the roll and pitch integrators, with Q = 8 I and R = 0.5 I.
    reference_gain = 3.80499688

    # etc
    pos_indices = (0, 1,)
    angle_indices = (7, 8, 9)
    gust_bounds = (
        (0.0, 0.0, 0.0, -0.2, -0.2, -0.2, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0),
    )

    dt, duration = 0.03, 12.0
    failure_penalty = 10.0

    def reference_control(self, x, excitation):
        uref = excitation.copy()
        uref[..., 1:3] -= self.reference_gain * x[..., 7:9]
        return uref

    def true_dynamics(self, raw_x, u):
        # x_dot = f(x) + B(x)U
        thrust, roll, pitch = np.moveaxis(raw_x[..., 6:9], -1, 0)
        acceleration = np.stack((
            -thrust * np.sin(pitch),
            thrust * np.cos(pitch) * np.sin(roll),
            thrust * np.cos(pitch) * np.cos(roll) - GRAVITY,
        ), axis=-1)
        return np.concatenate((raw_x[..., 3:6], acceleration, u), axis=-1)

    learned_dynamics = true_dynamics

    def failed(self, x):
        return (x[..., 2] <= self.x_bounds[0][2]) | (
            np.cos(x[..., 7]) * np.cos(x[..., 8]) < np.cos(MAX_TILT)
        )


class LearnedQuadrotorEnv(QuadrotorEnv):
    def __init__(self, model, **kwargs):
        super().__init__(**kwargs)
        # f, B = model(x,u)
        self.model = model

    def get_f_and_B(self, x, u):
        return self._learned_f_and_B(x, u)

    def learned_dynamics(self, x, u):
        # x_dot = f(x) + B(x)U
        f, B = self.get_f_and_B(x, u)
        return f + B @ u
