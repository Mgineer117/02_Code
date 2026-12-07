"""Offline CV-STEM metric synthesis for continuous-time control-affine dynamics."""

import numpy as np
import torch

from .fusion import solve_dual


def synthesize_metrics(env, x, *, rate, dt_W=1.0, gain_weight=1.0):
    """Return one positive-definite metric per sample of x, with shape (N, n, n).

    Use the environment's dynamics at zero control, preferring learned getters when present.
    Solve the CV-STEM dual with MOSEK Fusion.
    """
    env = env.unwrapped
    x = np.atleast_2d(np.asarray(x, dtype=float))
    zero_input = np.zeros((len(x), env.u_dim))
    n = x.shape[1]

    get_jacobian = getattr(env, "get_learned_A_Jacobian", env.get_A_Jacobian)
    get_f_and_B = getattr(env, "get_learned_f_and_B", env.get_f_and_B)
    jacobians = get_jacobian(x, zero_input)
    with torch.no_grad():
        _, input_matrices = get_f_and_B(x, zero_input)
    if torch.is_tensor(input_matrices):
        input_matrices = input_matrices.detach().cpu().numpy()
    input_matrices = np.broadcast_to(input_matrices, (len(x), n, env.u_dim))

    return solve_dual(jacobians, input_matrices, rate=rate, dt_W=dt_W, gain_weight=gain_weight)
