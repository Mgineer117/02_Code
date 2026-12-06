"""Quadrotor dynamics with x ordered as [position, velocity, thrust, roll, pitch, yaw]."""

import numpy as np
import torch

from contractionRL.dynamics.models import DynamicsModelEnsemble

from .tracking import TrackingEnv

GRAVITY = 9.81
MAX_TILT = np.pi / 6.0


class QuadrotorEnv(TrackingEnv):
    # x: [px, py, pz, vx, vy, vz, thrust, roll, pitch, yaw]
    dynamics_pos_indices = (0, 1)
    x_bounds = (
        (-30.0, -30.0, 0.0, -2.0, -2.0, -2.0, 0.5 * GRAVITY, -MAX_TILT, -MAX_TILT, -MAX_TILT),
        (30.0, 30.0, 30.0, 2.0, 2.0, 2.0, 2.0 * GRAVITY, MAX_TILT, MAX_TILT, MAX_TILT),
    )
    xref_bounds = (
        (-10.0, -10.0, 10.0, -0.25, -0.25, -0.125, 0.875 * GRAVITY, -MAX_TILT / 4, -MAX_TILT / 4, -MAX_TILT / 4),
        (10.0, 10.0, 20.0, 0.25, 0.25, 0.125, 1.325 * GRAVITY, MAX_TILT / 4, MAX_TILT / 4, MAX_TILT / 4),
    )
    error_bounds = (
        (-5.0, -5.0, -5.0, -0.125, -0.125, -0.125, -0.3 * GRAVITY, -MAX_TILT / 4, -MAX_TILT / 4, -MAX_TILT / 4),
        (5.0, 5.0, 5.0, 0.125, 0.125, 0.125, 0.3 * GRAVITY, MAX_TILT / 4, MAX_TILT / 4, MAX_TILT / 4),
    )
    

    # u: [thrust_rate, roll_rate, pitch_rate, yaw_rate]
    u_bounds = ((-20.0, -1.5, -1.5, -1.0), (20.0, 1.5, 1.5, 1.0))
    uref_bounds = ((-10.0, -0.75, -0.75, -0.5), (10.0, 0.75, 0.75, 0.5))

    # etc
    pos_indices = (0, 1,)
    angle_indices = (7, 8, 9)
    gust_bounds = (
        (0.0, 0.0, 0.0, -0.2, -0.2, -0.2, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0),
    )
    reference_excitation = 0.005
    # Half the discrete LQR gain for roll and pitch, with Q = 8 I and R = 6 I.
    reference_gain = 0.567436865
    # Hover feedback on [vz, thrust - g] with a separately tuned thrust-error gain.
    reference_thrust_gain = (0.246053945, 1.0)

    dt, duration = 0.03, 9.0
    failure_penalty = 10.0

    def reference_control(self, x, excitation):
        uref = excitation.copy()
        vz_gain, thrust_gain = self.reference_thrust_gain
        uref[..., 0] -= vz_gain * x[..., 5] + thrust_gain * (x[..., 6] - GRAVITY)
        uref[..., 1:3] -= self.reference_gain * x[..., 7:9]
        return uref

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
        thrust, roll, pitch = ops.moveaxis(x[..., 6:9], -1, 0)
        acceleration = ops.stack((
            -thrust * ops.sin(pitch),
            thrust * ops.cos(pitch) * ops.sin(roll),
            thrust * ops.cos(pitch) * ops.cos(roll) - GRAVITY,
        ), axis=-1)
        f = ops.concatenate((x[..., 3:6], acceleration, ops.zeros_like(x[..., 6:])), axis=-1)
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

    def failed(self, x):
        return (x[..., 2] <= self.x_bounds[0][2]) | (
            np.cos(x[..., 7]) * np.cos(x[..., 8]) < np.cos(MAX_TILT)
        )


class LearnedQuadrotorEnv(QuadrotorEnv):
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
