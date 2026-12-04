"""Segway dynamics in state order [px, pitch, speed, pitch_rate]."""

import numpy as np
import torch

from .tracking import TrackingEnv


class SegwayEnv(TrackingEnv):
    # x: [px, pitch, speed, pitch_rate]
    x_bounds = ((-5.0, -0.90, -1.0, -np.pi), (5.0, 0.90, 1.0, np.pi))
    xref_bounds = ((-2.5, -0.45, -0.5, -np.pi / 2), (2.5, 0.45, 0.5, np.pi / 2))
    reference_excitation = 0.25
    # Discrete LQR about upright with Q = diag(30, 35, 4, 2) and R = 0.2.
    reference_gain = np.array([-10.47587042, -32.93856432, -25.46074223, -11.55510076])

    # u: [motor_voltage]
    u_bounds = ((-15.0,), (15.0,))
    uref_bounds = ((0.0,), (0.0,))

    angle_indices = (1,)
    gust_bounds = ((0.0, 0.0, -0.1, -0.1), (0.0, 0.0, 0.1, 0.1))

    dt, duration = 0.03, 15.0
    failure_penalty = 10.0

    def initial_raw_pair(self):
        # Sample a reference trajectory and an initial agent state
        x_0 = self.np_random.uniform([-2.0, 0.65, 0.0, -1.50], [2.0, 0.78, 0.05, -0.60])
        x_0[1:] *= self.np_random.choice([-1.0, 1.0])
        return np.zeros(4), x_0

    def reference_control(self, x, excitation):
        return excitation - (x @ self.reference_gain)[..., None]

    def true_dynamics(self, raw_x, u):
        # x_dot = f(x) + B(x)U
        _, pitch, speed, pitch_rate = np.moveaxis(raw_x, -1, 0)
        voltage = u[..., 0]
        c, s = np.cos(pitch), np.sin(pitch)
        dv = (c * (9.8 * s + 11.5 * speed) + 68.4 * speed - 1.2 * pitch_rate**2 * s) / (c - 24.7)
        dw = (-58.8 * speed * c - 243.5 * speed - s * (208.3 + pitch_rate**2 * c)) / (c**2 - 24.7)
        dv += (-1.8 * c - 10.9) / (c - 24.7) * voltage
        dw += (9.3 * c + 38.6) / (c**2 - 24.7) * voltage
        return np.stack((speed, pitch_rate, dv, dw), axis=-1)

    learned_dynamics = true_dynamics

    def failed(self, x):
        return np.abs(x[..., 1]) >= self.x_bounds[1][1]


class LearnedSegwayEnv(SegwayEnv):
    def __init__(self, model, **kwargs):
        super().__init__(**kwargs)
        # f, B = model(x,u)
        self.model = model

    def get_f_and_B(self, x, u):
        with torch.no_grad():
            f, B = self.model(x, u)
        return np.asarray(f), np.asarray(B)

    def learned_dynamics(self, x, u):
        # x_dot = f(x) + B(x)U
        f, B = self.get_f_and_B(x, u)
        return f + B @ u
