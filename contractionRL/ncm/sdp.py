"""Offline CV-STEM metric synthesis for continuous-time control-affine dynamics."""

import cvxpy as cp
import numpy as np
import torch


def synthesize_metrics(env, x, *, rate, dt_W=1.0, gain_weight=1.0, solver=cp.MOSEK):
    """Return one positive-definite metric per sample of x, with shape (N, n, n).

    Use the environment's dynamics at zero control, preferring learned getters when present.
    The CV-STEM sampling period defaults to the environment's time step.
    """
    env = env.unwrapped
    x = np.atleast_2d(np.asarray(x, dtype=float))
    zero_input = np.zeros((len(x), env.u_dim))
    n = x.shape[1]
    identity = np.eye(n)

    get_jacobian = getattr(env, "get_learned_A_Jacobian", env.get_A_Jacobian)
    get_f_and_B = getattr(env, "get_learned_f_and_B", env.get_f_and_B)
    jacobians = get_jacobian(x, zero_input)
    with torch.no_grad():
        _, input_matrices = get_f_and_B(x, zero_input)
    if torch.is_tensor(input_matrices):
        input_matrices = input_matrices.detach().cpu().numpy()
    input_matrices = np.broadcast_to(input_matrices, (len(x), n, env.u_dim))

    chi = cp.Variable()
    nu = cp.Variable()
    # Keep the recovered metric positive definite even when the drift contracts.
    constraints = [nu >= 1e-6]
    inverse_metrics = []

    for A, B in zip(jacobians, input_matrices, strict=True):
        W = cp.Variable((n, n), symmetric=True)
        inverse_metrics.append(W)
        residual = (W - identity) / dt_W + A @ W + W @ A.T + 2 * rate * W - 2 * nu * (B @ B.T)
        constraints.extend([W >> identity, chi * identity >> W, residual << 0])

    problem = cp.Problem(cp.Minimize(chi / rate + gain_weight * nu), constraints)
    problem.solve(solver=solver)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"CV-STEM solve returned {problem.status}")

    return nu.value * np.linalg.inv(np.stack([W.value for W in inverse_metrics]))
