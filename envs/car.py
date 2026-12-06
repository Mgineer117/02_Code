"""Car dynamics with x ordered as [px, py, yaw, speed]."""

import numpy as np
import torch

from contractionRL.dynamics.models import DynamicsModelEnsemble

from .tracking import TrackingEnv


class CarEnv(TrackingEnv):
    # x: [px, py, yaw, speed]
    x_bounds = ((-15.0, -15.0, -np.pi, 1.0), (15.0, 15.0, np.pi, 2.0))
    xref_bounds = ((-3.0, -3.0, -(1/3)*np.pi, 4/3), (3.0, 3.0, (1/3)*np.pi, 5/3))
    error_bounds = ((-2.0, -2.0, -(1/3)*np.pi, -1/3), (2.0, 2.0, (1/3)*np.pi, 1/3))
    
    # u: [yaw_rate, acceleration]
    u_bounds = ((-1.5, -2.0), (1.5, 2.0))
    uref_bounds = ((-1.0, 0.0), (1.0, 0.0))

    # etc
    pos_indices = (0, 1)
    angle_indices = (2,)
    gust_bounds = ((0.0, 0.0, 0.0, -0.05), (0.0, 0.0, 0.0, 0.05))
    reference_excitation = (1.0, 0.07)

    dt, duration = 0.03, 9.0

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
        _, _, yaw, speed = ops.moveaxis(x, -1, 0)
        zero = ops.zeros_like(speed)
        f = ops.stack((speed * ops.cos(yaw), speed * ops.sin(yaw), zero, zero), axis=-1)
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

    learned_dynamics = true_dynamics
    dynamics = true_dynamics

    def project(self, x):
        low, high = self.x_bounds
        x[3] = np.clip(x[3], low[3], high[3])
        return x


class LearnedCarEnv(CarEnv):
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

    
