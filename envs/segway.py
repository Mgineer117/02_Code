"""Segway dynamics with x ordered as [px, pitch, speed, pitch_rate]."""

import numpy as np
import torch

from contractionRL.dynamics.models import DynamicsModelEnsemble

from .tracking import TrackingEnv


class SegwayEnv(TrackingEnv):
    # x: [px, pitch, speed, pitch_rate]
    x_bounds = ((-5.0, -0.90, -1.0, -np.pi), (5.0, 0.90, 1.0, np.pi))
    xref_bounds = ((-2.0, -0.3, -1/3, -np.pi / 3), (2.0, 0.3, 1/3, np.pi / 3))
    error_bounds = ((-1.0, -0.1, -1/3, -np.pi / 3), (1.0, 0.1, 1/3, np.pi / 3))

    # u: [motor_voltage]
    u_bounds = ((-15.0,), (15.0,))
    uref_bounds = ((-5.0,), (5.0,))
    

    # etc
    pos_indices = (0,)
    angle_indices = (1,)
    gust_bounds = ((0.0, 0.0, -0.1, -0.1), (0.0, 0.0, 0.1, 0.1))
    reference_excitation = 0.25
    # Discrete LQR about upright with Q = diag(30, 35, 4, 2) and R = 0.2.
    # We add this as harmonic uref does not produce stabilizing; this adds harmonic + lqr_stabilizing.
    reference_gain = np.array([-10.47587042, -32.93856432, -25.46074223, -11.55510076])

    dt, duration = 0.03, 9.0
    failure_penalty = 10.0

    def reference_control(self, x, excitation):
        return excitation - (x @ self.reference_gain)[..., None]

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
        _, pitch, speed, pitch_rate = ops.moveaxis(x, -1, 0)
        c, s = ops.cos(pitch), ops.sin(pitch)
        dv = (c * (9.8 * s + 11.5 * speed) + 68.4 * speed - 1.2 * pitch_rate**2 * s) / (c - 24.7)
        dw = (-58.8 * speed * c - 243.5 * speed - s * (208.3 + pitch_rate**2 * c)) / (c**2 - 24.7)
        f = ops.stack((speed, pitch_rate, dv, dw), axis=-1)
        zero = ops.zeros_like(speed)
        B = ops.stack((
            zero, zero, (-1.8 * c - 10.9) / (c - 24.7), (9.3 * c + 38.6) / (c**2 - 24.7),
        ), axis=-1)[..., None]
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

    learned_dynamics = true_dynamics
    dynamics = true_dynamics

    def failed(self, x):
        return np.abs(x[..., 1]) >= self.x_bounds[1][1]


class LearnedSegwayEnv(SegwayEnv):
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
