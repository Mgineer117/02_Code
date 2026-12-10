"""Offline CV-STEM metric synthesis for continuous-time control-affine dynamics."""

from threading import Event, Thread

import cvxpy as cp
import cvxpy.settings as settings
import numpy as np
import torch
from cvxpy.reductions.cone2cone import affine2direct as cones
from cvxpy.reductions.solvers.conic_solvers.mosek_conif import MOSEK, vectorized_lower_tri_to_triples
from tqdm import tqdm

class SparseMosek(MOSEK):
    """CVXPY adapter for the sparse semidefinite constraints in CV-STEM."""

    def name(self):
        return "SPARSE_MOSEK"

    def apply(self, problem):
        if not problem.formatted:
            problem = self.format_constraints(problem, self.EXP_CONE_ORDER)
        data, inverse_data = cones.Dualize.apply(problem)
        A, c, domains = data[settings.A], data[settings.C], data["K_dir"]

        # Scalar and second-order cones precede the PSD blocks.
        psd_start = domains[cones.FREE] + domains[cones.NONNEG] + sum(domains[cones.SOC])
        psd_columns = A[:, psd_start:].tocsc()
        psd_objective = c[psd_start:]
        data[settings.A] = A[:, :psd_start]
        data[settings.C] = c[:psd_start]
        data[settings.PARAM_PROB] = problem

        A_blocks, c_blocks = [], []
        start = 0
        for block_index, dim in enumerate(domains[cones.PSD]):
            stop = start + dim * (dim + 1) // 2
            block = psd_columns[:, start:stop].tocsr()
            # The nonzero rows are the only rows that contribute PSD coefficients.
            for row in np.flatnonzero(np.diff(block.indptr)):
                coefficients = vectorized_lower_tri_to_triples(block[[int(row)], :].tocoo(), dim)
                A_blocks.append((int(row), block_index, coefficients))
            c_blocks.append((block_index, vectorized_lower_tri_to_triples(psd_objective[start:stop], dim)))
            start = stop

        data["A_bar_data"] = A_blocks
        data["c_bar_data"] = c_blocks
        return data, inverse_data

class InfeasibleMetricError(RuntimeError):
    """The solver certified that the metric synthesis SDP is infeasible."""



EPS = 1e-2

def synthesize_cvstem_metrics(env, x, *, lbd, dt_W=1.0, iota=1.0, solver=cp.MOSEK):
    """Return one positive-definite metric per sample of x, with shape (N, n, n).

    Use the environment's dynamics at zero control, preferring learned getters when present.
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

    samples = zip(jacobians, input_matrices, strict=True)
    for A, B in tqdm(samples, total=len(x), desc="Building CV-STEM LMIs", unit="state"):
        W = cp.Variable((n, n), symmetric=True)
        inverse_metrics.append(W)
        residual = (W - identity) / dt_W + A @ W + W @ A.T + 2 * (lbd + EPS) * W - 2 * nu * (B @ B.T)
        constraints.extend([W >> identity, chi * identity >> W, residual << 0])

    problem = cp.Problem(cp.Minimize(chi / lbd + iota * nu), constraints)
    problem.solve(solver=SparseMosek() if solver == cp.MOSEK else solver, verbose=True)

    if problem.status == cp.INFEASIBLE:
        raise InfeasibleMetricError("CV-STEM solve returned infeasible")
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"CV-STEM solve returned {problem.status}")

    return nu.value * np.linalg.inv(np.stack([W.value for W in inverse_metrics]))


def synthesize_freeY_metrics(env, x, *, lbd, dt_W=1.0, iota=1.0, solver=cp.MOSEK):
    """Return one positive-definite metric per sample of x, with shape (N, n, n).

    Use the environment's dynamics at zero control, preferring learned getters when present.
    Optimize a differential feedback gain Y @ inv(W) at each sample.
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

    samples = zip(jacobians, input_matrices, strict=True)
    for A, B in tqdm(samples, total=len(x), desc="Building Free Y LMIs", unit="state"):
        W = cp.Variable((n, n), symmetric=True)
        Y = cp.Variable((env.u_dim, n))
        inverse_metrics.append(W)
        BY = B @ Y
        residual = (W - identity) / dt_W + A @ W + W @ A.T + 2 * (lbd + EPS) * W + BY + BY.T
        constraints.extend([
            W >> identity, chi * identity >> W, residual << 0,
            cp.norm(Y, "fro") <= nu * np.linalg.norm(B, "fro"),
        ])

    problem = cp.Problem(cp.Minimize(chi / lbd + iota * nu), constraints)
    problem.solve(solver=SparseMosek() if solver == cp.MOSEK else solver, verbose=True)

    if problem.status == cp.INFEASIBLE:
        raise InfeasibleMetricError("CV-STEM solve returned infeasible")
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Free-Y solve returned {problem.status}")

    return nu.value * np.linalg.inv(np.stack([W.value for W in inverse_metrics]))
