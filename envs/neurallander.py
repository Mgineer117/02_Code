"""NeuralLander dynamics with the original CARL ground-effect checkpoint."""

from pathlib import Path

import numpy as np
import torch

from .tracking import TrackingEnv

GRAVITY = 9.81
MASS = 1.47
DRONE_HEIGHT = 0.09
ROTOR_SPEED = 6508.0 / 8000.0
HORIZONTAL_LIMIT = 2.0
HORIZONTAL_CORNER = np.sqrt(2.0) * HORIZONTAL_LIMIT
VERTICAL_MIN = HORIZONTAL_CORNER / np.tan(np.pi / 6.0)
VERTICAL_MAX = np.sqrt((1.7 * GRAVITY)**2 - HORIZONTAL_CORNER**2)
WEIGHTS_PATH = Path(__file__).parent / "assets" / "neurallander" / "Fa_net_12_3_full_Lip16.pth"


class NeuralLanderEnv(TrackingEnv):
    # x: [px, py, height_agl, vx, vy, vz]
    x_bounds = ((-6.0, -6.0, 0.0, -1.0, -1.0, -1.0), (6.0, 6.0, 1.4, 1.0, 1.0, 1.0))
    xref_bounds = ((-3.0, -3.0, 0.35, -0.5, -0.5, -0.5), (3.0, 3.0, 1.05, 0.5, 0.5, 0.5))
    reference_excitation = 0.25
    include_reference_trim = True

    # u: [ax, ay, az] relative to hover
    u_bounds = (
        (-HORIZONTAL_LIMIT, -HORIZONTAL_LIMIT, VERTICAL_MIN - GRAVITY),
        (HORIZONTAL_LIMIT, HORIZONTAL_LIMIT, VERTICAL_MAX - GRAVITY),
    )
    uref_bounds = (
        (-HORIZONTAL_LIMIT / 2, -HORIZONTAL_LIMIT / 2, (VERTICAL_MIN - GRAVITY) / 2),
        (HORIZONTAL_LIMIT / 2, HORIZONTAL_LIMIT / 2, (VERTICAL_MAX - GRAVITY) / 2),
    )

    angle_indices = ()
    gust_bounds = ((0.0, 0.0, 0.0, -0.2, -0.2, -0.2), (0.0, 0.0, 0.0, 0.2, 0.2, 0.2))

    dt, duration = 0.03, 6.0

    def __init__(self):
        super().__init__()
        weights = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        self.layers = tuple((weights[f"fc{i}.weight"].numpy(), weights[f"fc{i}.bias"].numpy()) for i in range(1, 5))

    def initial_raw_pair(self):
        # Sample a reference trajectory and an initial agent state
        xref_0 = self.np_random.uniform([-2.0, -2.0, 0.5, 0.25, 0.0, 0.0], [2.0, 2.0, 1.0, 0.25, 0.0, 0.0])
        limit = np.array([1.0, 1.0, 0.35, 0.35, 0.35, 0.15])
        return xref_0, xref_0 + self.np_random.uniform(-limit, limit)

    def aerodynamic_force(self, x):
        # Network inputs are height, velocity, level attitude, and four rotor speeds.
        rotor_features = np.broadcast_to(
            (0.0, 0.0, 0.0, 1.0, *([ROTOR_SPEED] * 4)), (*x.shape[:-1], 8)
        )
        features = np.concatenate(
            (x[..., 2:3] + DRONE_HEIGHT, x[..., 3:], rotor_features), axis=-1, dtype=np.float32
        )
        for weights, bias in self.layers[:-1]:
            features = np.maximum(features @ weights.T + bias, 0.0)
        weights, bias = self.layers[-1]
        return features @ weights.T + bias

    def reference_trim(self, xref_0):
        return -self.aerodynamic_force(xref_0) / MASS

    def true_dynamics(self, raw_x, u):
        # x_dot = f(x) + B(x)U
        return np.concatenate((raw_x[..., 3:], self.aerodynamic_force(raw_x) / MASS + u), axis=-1)

    learned_dynamics = true_dynamics

    def failed(self, x):
        low, high = self.x_bounds
        outside = ((x < low) | (x > high)).any(axis=-1)
        return outside | (x[..., 2] <= 0.0)

    def project(self, x):
        low, high = self.x_bounds
        x[2:] = np.clip(x[2:], low[2:], high[2:])
        return x


class LearnedNeuralLanderEnv(NeuralLanderEnv):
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
