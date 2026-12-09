"""Fit an NCM and use its geodesic energy in a two-stage CLF controller."""

import torch
from stable_baselines3.common.policies import BasePolicy

from contractionRL.ncm.models import NeuralContractionMetric

from .cvstemlqr_policy import CVSTEMLQR


def solve_clf_qp(coefficients, residual, lower, upper):
    """Minimize slack for residual + coefficients @ du <= slack, then minimize ||du||²."""
    lp_control = torch.where(coefficients > 0, lower, upper)
    minimum = (coefficients * lp_control).sum(dim=-1)
    slack = (residual + minimum).clamp_min(0)
    limit = torch.maximum(-residual, minimum)

    # The QP solution is clip(-multiplier * coefficients, lower, upper).
    # Locate the linear segment that crosses the constraint and interpolate on it.
    divisor = torch.where(coefficients != 0, coefficients, 1)
    zero = torch.zeros_like(limit[:, None])
    multipliers = torch.cat((zero, -lower / divisor, -upper / divisor), dim=-1)
    multipliers = multipliers.clamp_min(0).sort(dim=-1).values
    candidates = (-multipliers[..., None] * coefficients[:, None]).clamp(lower[:, None], upper[:, None])
    values = (candidates * coefficients[:, None]).sum(dim=-1)
    right = (values > limit[:, None]).sum(dim=-1).clamp_max(values.shape[-1] - 1)
    left = (right - 1).clamp_min(0)
    batch = torch.arange(len(limit), device=limit.device)
    gap = values[batch, left] - values[batch, right]
    fraction = (values[batch, left] - limit) / torch.where(gap > 0, gap, 1)
    du = torch.lerp(candidates[batch, left], candidates[batch, right], fraction.clamp(0, 1)[:, None])
    return du, slack


class NCMCLFQPPolicy(BasePolicy):
    def __init__(self, observation_space, action_space, env_class, dynamics_model, metric_bounds):
        super().__init__(observation_space, action_space)
        x_dim = observation_space["x"].shape[0]
        embed_x_dim = dynamics_model.models[0].x_embed_dim
        self.metric = NeuralContractionMetric(x_dim, embed_x_dim, *metric_bounds)
        self.dynamics_model = dynamics_model.requires_grad_(False).eval()
        self.plant = env_class(model=self.dynamics_model)

    @torch.enable_grad()
    def energy_and_gradients(self, x, xref):
        """Approximate geodesic energy and differentiate it at the fixed endpoints."""
        segments = 8
        x = x.detach().clone()
        xref = xref.detach()
        angles = list(self.plant.angle_indices)
        angle_error = x[:, angles] - xref[:, angles]
        x[:, angles] = xref[:, angles] + (angle_error + torch.pi) % (2 * torch.pi) - torch.pi

        def path_energy(x, xref, interior):
            path = torch.cat((xref[:, None], interior, x[:, None]), dim=1)
            increments = path.diff(dim=1)
            midpoints = (path[:, :-1] + path[:, 1:]) / 2
            metric = self.metric(self.plant.encode_x(midpoints))
            return segments * (increments * (metric @ increments.unsqueeze(-1)).squeeze(-1)).sum(dim=(1, 2))

        fractions = torch.linspace(0, 1, segments + 1, dtype=x.dtype, device=x.device)[1:-1, None]
        interior = torch.lerp(xref[:, None], x[:, None], fractions).contiguous().requires_grad_()
        optimizer = torch.optim.LBFGS([interior], max_iter=20, line_search_fn="strong_wolfe")

        def closure():
            energy = path_energy(x, xref, interior).sum()
            gradient, = torch.autograd.grad(energy, interior)
            interior.grad = gradient.contiguous()
            return energy

        optimizer.step(closure)
        # At a stationary path, the interior-node derivative drops out of dE/dx.
        x, xref = x.requires_grad_(), xref.requires_grad_()
        energy = path_energy(x, xref, interior.detach())
        grad_x, grad_xref = torch.autograd.grad(energy.sum(), (x, xref))
        return energy.detach(), grad_x, grad_xref

    def _predict(self, observation, deterministic=False):
        x = observation["x"].float()
        xref = observation["xref"].to(x)
        uref = observation["uref"].to(x)
        energy, grad_x, grad_xref = self.energy_and_gradients(x, xref)

        f, B = self.plant.get_learned_f_and_B(x, uref)
        f_ref, B_ref = self.plant.get_learned_f_and_B(xref, uref)
        x_dot = f + (B @ uref.unsqueeze(-1)).squeeze(-1)
        xref_dot = f_ref + (B_ref @ uref.unsqueeze(-1)).squeeze(-1)
        coefficients = (grad_x.unsqueeze(-2) @ B).squeeze(-2)
        residual = (grad_x * x_dot + grad_xref * xref_dot).sum(dim=-1) + 2 * self.lbd * energy
        lower = x.new_tensor(self.action_space.low) - uref
        upper = x.new_tensor(self.action_space.high) - uref
        du, _ = solve_clf_qp(coefficients.double(), residual.double(), lower.double(), upper.double())
        return uref + du.to(uref)


class NCMCLFQP(CVSTEMLQR):
    def __init__(self, env, *, lbd=0.5, policy=NCMCLFQPPolicy, **kwargs):
        self.lbd = lbd
        super().__init__(env, policy=policy, **kwargs)

    def _setup_model(self, dynamics_model=None):
        super()._setup_model(dynamics_model)
        self.policy.lbd = self.lbd
