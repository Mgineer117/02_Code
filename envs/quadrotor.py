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
        (-20.0, -20.0, 0.0, -2.0, -2.0, -2.0, 0.5 * GRAVITY, -MAX_TILT, -MAX_TILT, -MAX_TILT),
        (20.0, 20.0, 20.0, 2.0, 2.0, 2.0, 1.5 * GRAVITY, MAX_TILT, MAX_TILT, MAX_TILT),
    )
    xref_bounds = (
        (-5.0, -5.0, 7.5, -0.25, -0.25, -0.125, 0.875 * GRAVITY, -MAX_TILT / 3, -MAX_TILT / 3, -MAX_TILT / 3),
        (5.0, 5.0, 12.5, 0.25, 0.25, 0.125, 1.125 * GRAVITY, MAX_TILT / 3, MAX_TILT / 3, MAX_TILT / 3),
    )
    error_bounds = (
        (-5.0, -5.0, -2.5, -0.125, -0.125, -0.125, -0.2 * GRAVITY, -MAX_TILT / 3, -MAX_TILT / 3, -MAX_TILT / 3),
        (5.0, 5.0, 2.5, 0.125, 0.125, 0.125, 0.2 * GRAVITY, MAX_TILT / 3, MAX_TILT / 3, MAX_TILT / 3),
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
    reference_excitation = (0.25, 0.005, 0.005, 0.005)
    # Discrete hover LQR on [vy, roll] or [-vx, pitch], with Q = diag(0.0009, 1/3) and R = 4.
    reference_gain = (0.014862368, 0.613264370)
    # Discrete hover LQR on [vz, thrust - g], with Q = diag(0.19, 1) and R = 9.
    reference_thrust_gain = (0.143921837, 0.632132422)

    dt, duration = 0.03, 9.0
    failure_penalty = 100.0

    def reference_control(self, x, excitation):
        uref = excitation.copy()
        velocity_gain, tilt_gain = self.reference_gain
        vz_gain, thrust_gain = self.reference_thrust_gain
        uref[..., 0] -= vz_gain * x[..., 5] + thrust_gain * (x[..., 6] - GRAVITY)
        uref[..., 1] -= velocity_gain * x[..., 4] + tilt_gain * x[..., 7]
        uref[..., 2] += velocity_gain * x[..., 3] - tilt_gain * x[..., 8]
        return uref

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
