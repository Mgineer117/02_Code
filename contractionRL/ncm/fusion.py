"""Solve the CV-STEM dual using MOSEK Fusion.

The dual is derived from the primal SDP in sdp.py using semidefinite duality.
See MOSEK's Modeling Cookbook, section 8.6.
https://docs.mosek.com/modeling-cookbook/duality.html#semidefinite-duality-and-lmis

The batched PSD variables follow MOSEK's Fusion example SDO3.
https://docs.mosek.com/latest/pythonfusion/tutorial-sdo-shared.html#example-sdo3
"""

import numpy as np
from mosek.fusion import Domain, Expr, Matrix, Model, ObjectiveSense, SolutionStatus


def solve_dual(jacobians, input_matrices, *, rate, dt_W, gain_weight):
    count, n, _ = jacobians.shape
    BBT = input_matrices @ input_matrices.swapaxes(-1, -2)

    sample, row, col = np.nonzero(jacobians)
    A_transpose = Matrix.sparse(
        count * n, count * n,
        (sample * n + col).astype(np.int32),
        (sample * n + row).astype(np.int32),
        jacobians[sample, row, col],
    )
    indices = np.arange(count * n * n, dtype=np.int32).reshape(count, n, n)
    diagonal = indices.diagonal(axis1=1, axis2=2).ravel()
    transpose = indices.swapaxes(-1, -2).ravel()
    rows, cols = np.tril_indices(n)
    lower_triangle = indices[:, rows, cols].ravel()
    # Off-diagonal entries contribute twice to the symmetric matrix inner product.
    weights = np.tile(np.where(rows == cols, 1.0, 2.0), count)
    min_nu = 1e-6

    with Model("CV-STEM") as model:
        # Multipliers for W >= I, chi * I >= W, and the contraction inequality.
        psd = Domain.inPSDCone(n, count)
        P = Expr.flatten(model.variable("P", psd))
        Q = Expr.flatten(model.variable("Q", psd))
        R = Expr.flatten(model.variable("R", psd))
        mu = model.variable("mu", 1, Domain.greaterThan(0.0)).index(0)

        AtR = Expr.flatten(Expr.mul(A_transpose, Expr.reshape(R, [count * n, n])))
        stationarity = Expr.add([
            P, Expr.neg(Q), Expr.mul(-(1 / dt_W + 2 * rate), R),
            Expr.neg(AtR), Expr.neg(AtR.pick(transpose)),
        ])
        W_constraint = model.constraint(
            Expr.mulElm(weights, stationarity.pick(lower_triangle)), Domain.equalsTo(0.0),
        )
        model.constraint(Expr.sum(Q.pick(diagonal)), Domain.equalsTo(1 / rate))
        nu_constraint = model.constraint(
            Expr.add(Expr.mul(2.0, Expr.dot(BBT.astype(float).ravel(), R)), mu),
            Domain.equalsTo(gain_weight),
        )
        model.objective(ObjectiveSense.Maximize, Expr.add([
            Expr.sum(P.pick(diagonal)), Expr.mul(-1 / dt_W, Expr.sum(R.pick(diagonal))), Expr.mul(min_nu, mu),
        ]))
        model.solve()
        status = model.getDualSolutionStatus()
        if status != SolutionStatus.Optimal:
            raise RuntimeError(f"CVSTEM solve returned {status}")

        # The equality multipliers recover the primal W and nu.
        W = np.empty((count, n, n))
        entries = W_constraint.dual().reshape(count, -1)
        W[:, rows, cols] = W[:, cols, rows] = entries
        nu = nu_constraint.dual()[0]

    return nu * np.linalg.inv(W)
