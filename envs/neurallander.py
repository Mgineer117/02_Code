"""NeuralLander dynamics with the original CARL ground-effect checkpoint."""

from pathlib import Path

import numpy as np
import torch

from contractionRL.dynamics.models import DynamicsModelEnsemble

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
    dynamics_pos_indices = (0, 1)
    x_bounds = ((-6.0, -6.0, 0.0, -1.0, -1.0, -1.0), (6.0, 6.0, 1.4, 1.0, 1.0, 1.0))
    xref_bounds = ((-2.0, -2.0, 0.45, -0.3, -0.3, -0.3), (2.0, 2.0, 0.65, 0.3, 0.3, 0.3))
    error_bounds = ((-1.0, -1.0, -0.25, -0.25, -0.25, -0.15), (1.0, 1.0, 0.25, 0.25, 0.25, 0.15))

    # u: [ax, ay, az] relative to hover
    u_bounds = (
        (-HORIZONTAL_LIMIT, -HORIZONTAL_LIMIT, VERTICAL_MIN - GRAVITY),
        (HORIZONTAL_LIMIT, HORIZONTAL_LIMIT, VERTICAL_MAX - GRAVITY),
    )
    uref_bounds = (
        (-HORIZONTAL_LIMIT / 2, -HORIZONTAL_LIMIT / 2, (VERTICAL_MIN - GRAVITY) / 2),
        (HORIZONTAL_LIMIT / 2, HORIZONTAL_LIMIT / 2, (VERTICAL_MAX - GRAVITY) / 2),
    )
    # Velocity LQR linearized at 0.65 m and zero velocity, with Q = diag(1, 1, 2), R = 4 I.
    reference_gain = np.array([
        [0.31222635, 0.01736897, -0.00217288],
        [0.01690059, 0.38404462, 0.02589144],
        [-0.00362598, 0.02661861, 0.71512248],
    ])

    # etc
    pos_indices = (0, 1,)
    angle_indices = ()
    gust_bounds = ((0.0, 0.0, 0.0, -0.2, -0.2, -0.2), (0.0, 0.0, 0.0, 0.2, 0.2, 0.2))
    reference_excitation = 0.25
    include_reference_trim = True

    dt, duration = 0.03, 9.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        weights = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        self.layers = tuple((weights[f"fc{i}.weight"].numpy(), weights[f"fc{i}.bias"].numpy()) for i in range(1, 5))

    def aerodynamic_force(self, x):
        # Network inputs are height, velocity, level attitude, and four rotor speeds.
        rotor_features = (0.0, 0.0, 0.0, 1.0, *([ROTOR_SPEED] * 4))
        x_features = (x[..., 2:3] + DRONE_HEIGHT, x[..., 3:])
        if torch.is_tensor(x):
            rotors = x.new_tensor(rotor_features).expand(*x.shape[:-1], 8)
            features = torch.cat((*x_features, rotors), dim=-1).float()
            layers = tuple((features.new_tensor(weights), features.new_tensor(bias)) for weights, bias in self.layers)
        else:
            rotors = np.broadcast_to(rotor_features, (*x.shape[:-1], 8))
            features = np.concatenate((*x_features, rotors), axis=-1, dtype=np.float32)
            layers = self.layers
        for weights, bias in layers[:-1]:
            features = features @ weights.T + bias
            features = features.relu() if torch.is_tensor(x) else np.maximum(features, 0.0)
        weights, bias = layers[-1]
        return features @ weights.T + bias

    def reference_trim(self, xref_0):
        return -self.aerodynamic_force(xref_0) / MASS

    def reference_control(self, x, excitation):
        return excitation - x[..., 3:] @ self.reference_gain.T

    def encode_x(self, x):
        ops = torch if torch.is_tensor(x) else np
        features = []
        for i, value in enumerate(ops.moveaxis(x, -1, 0)):
            if i in self.angle_indices:
                features.extend((ops.cos(value), ops.sin(value)))
            elif i not in self.pos_indices:
                features.append(value)
        return ops.stack(features, axis=-1) if features else x[..., :0]

    def get_f_and_B(self, x, u):
        ops = torch if torch.is_tensor(x) else np
        f = ops.concatenate((x[..., 3:], self.aerodynamic_force(x) / MASS), axis=-1)
        B = ops.eye(self.x_dim, dtype=f.dtype, device=f.device)[:, -self.u_dim:]
        return f, B

    def get_A_Jacobian(self, x, u):
        return self._dynamics_jacobian(x, u, self.get_f_and_B)

    def _dynamics_jacobian(self, x, u, get_f_and_B):
        x = torch.as_tensor(x, dtype=torch.float64)
        u = torch.as_tensor(u, dtype=x.dtype, device=x.device)
        batch_shape = torch.broadcast_shapes(x.shape[:-1], u.shape[:-1])
        x = x.expand(*batch_shape, self.x_dim).reshape(-1, self.x_dim)
        u = u.expand(*batch_shape, self.u_dim).reshape(-1, self.u_dim)

        def x_dot(x, u):
            f, B = get_f_and_B(x, u)
            return f + B @ u.to(B)

        A = torch.func.vmap(torch.func.jacrev(x_dot))(x, u)
        return A.reshape(*batch_shape, self.x_dim, self.x_dim).detach().cpu().numpy()

    def true_dynamics(self, x, u):
        f, B = self.get_f_and_B(x, u)
        return f + (B @ np.expand_dims(u, -1)).squeeze(-1), {"f": f, "B": B}

    dynamics = true_dynamics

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

    def get_learned_f_and_B(self, x, u):
        x = self.encode_x(x)
        if isinstance(self.model, DynamicsModelEnsemble):
            f, B = self.model.predict_members(torch.as_tensor(x, dtype=torch.float32))
            f, B = f.mean(dim=0), B.mean(dim=0)
        else:
            f, B = self.model(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(u, dtype=torch.float32))
        return f, B

    def get_learned_A_Jacobian(self, x, u):
        return self._dynamics_jacobian(x, u, self.get_learned_f_and_B)

    def dynamics(self, x, u, as_tensor=False):
        # x_dot = f(x) + B(x)u
        if as_tensor:
            f, B = self.get_learned_f_and_B(x, u)
            u = torch.as_tensor(u, dtype=B.dtype, device=B.device)
            return f + (B @ u.unsqueeze(-1)).squeeze(-1), {"f": f, "B": B}
        else:
            with torch.no_grad():
                f, B = self.get_learned_f_and_B(x, u)
                f, B = f.detach().cpu().numpy(), B.detach().cpu().numpy()
                return f + (B @ np.expand_dims(u, -1)).squeeze(-1), {"f": f, "B": B}
