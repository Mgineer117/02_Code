"""Car dynamics in state order [px, py, yaw, speed]."""

import numpy as np
import torch

from .tracking import TrackingEnv


class CarEnv(TrackingEnv):
    # x: [px, py, yaw, speed]
    x_bounds = ((-45.0, -45.0, -np.pi, 1.0), (45.0, 45.0, np.pi, 2.0))
    xref_bounds = ((-45.0, -45.0, -np.pi, 1.0), (45.0, 45.0, np.pi, 2.0))
    reference_excitation = (1.0, 0.07)

    # u: [yaw_rate, acceleration]
    u_bounds = ((-1.5, -2.0), (1.5, 2.0))
    uref_bounds = ((-1.0, 0.0), (1.0, 0.0))

    angle_indices = (2,)
    gust_bounds = ((0.0, 0.0, 0.0, -0.05), (0.0, 0.0, 0.0, 0.05))

    dt, duration = 0.03, 15.0

    def initial_raw_pair(self):
        # Sample a reference trajectory and an initial agent state
        xref_0 = self.np_random.uniform([-20.0, -20.0, -1.0, 1.5], [20.0, 20.0, 1.0, 1.5])
        error = self.np_random.uniform([-1.0, -1.0, -1.0, -0.5], [1.0, 1.0, 1.0, 0.5])
        return xref_0, xref_0 + error

    def true_dynamics(self, raw_x, u):
        # x_dot = f(x) + B(x)U
        _, _, yaw, speed = np.moveaxis(raw_x, -1, 0)
        yaw_rate, acceleration = np.moveaxis(u, -1, 0)
        return np.stack((speed * np.cos(yaw), speed * np.sin(yaw), yaw_rate, acceleration), axis=-1)

    learned_dynamics = true_dynamics

    def project(self, x):
        low, high = self.x_bounds
        x[3] = np.clip(x[3], low[3], high[3])
        return x


class LearnedCarEnv(CarEnv):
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

    
