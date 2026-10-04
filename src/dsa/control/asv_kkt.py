"""Selected-branch KKT system of the ASV MPC (paper eqs. mpc_kkt, shared_kkt).

At an IPOPT solution, the active set collects channel inequalities with
g_i = 0 and variable bounds at their limits. With omega = (z, lambda_eq,
lambda_Ag, lambda_Ax),

  F_omega = [[H, J_eq^T, J_Ag^T, E^T], [J_eq, 0, 0, 0], [J_Ag, 0, 0, 0], [E, 0, 0, 0]],

and D omega = -F_omega^{-1} [F_eta  F_theta] from one LU factorization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import casadi as ca
import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as splinalg

from .asv_mpc import ASVMPC, ASVSolution


@dataclass
class ASVLinearization:
    supported: bool
    reason: str
    du_deta: np.ndarray | None = None
    signature: np.ndarray | None = None      # Psi(eta_hat) = (u0, slacks, multipliers)
    dpsi_deta: np.ndarray | None = None      # rows of D_eta Psi (physical eta)
    row_keys: tuple = ()
    n_inputs: int = 2
    active_keys: tuple = ()
    lu: tuple | None = field(default=None, repr=False)
    F_theta: np.ndarray | None = field(default=None, repr=False)
    P_u: np.ndarray | None = field(default=None, repr=False)
    kkt_matrix: np.ndarray | None = field(default=None, repr=False)
    kkt_condition: float = np.inf
    timing: dict = field(default_factory=dict)


class ASVKKT:
    def __init__(self, mpc: ASVMPC, activity_tol=1e-6, multiplier_tol=1e-7):
        self.mpc = mpc
        z, p = mpc.z, mpc.p
        lam = ca.SX.sym("lam", mpc.g.shape[0])
        lagrangian = mpc.cost + ca.dot(lam, mpc.g)
        grad = ca.gradient(lagrangian, z)
        eta_cols = range(mpc.slices["eta"].start, mpc.slices["eta"].stop)
        theta_cols = range(mpc.slices["theta"].start, mpc.slices["theta"].stop)
        p_eta = p[list(eta_cols)]
        self.fun = ca.Function("kkt_parts", [z, p, lam], [
            ca.hessian(lagrangian, z)[0], ca.jacobian(mpc.g, z), grad,
            ca.jacobian(grad, p[list(eta_cols)]), ca.jacobian(mpc.g, p[list(eta_cols)]),
            ca.jacobian(grad, p[list(theta_cols)]), ca.jacobian(mpc.g, p[list(theta_cols)]),
        ])
        del p_eta
        self.gfun = ca.Function("g", [mpc.z, mpc.p], [mpc.g])
        self.activity_tol, self.multiplier_tol = activity_tol, multiplier_tol
        names = []
        N = mpc.N
        for k in range(N):
            names += [("chan", k + 1, 0, "upper"), ("chan", k + 1, 0, "lower")]
        self.ineq_keys = names
        bound_keys = {}
        for k in range(N + 1):
            for i in range(6):
                bound_keys[mpc.x_index(k, i)] = ("x", k, i)
        for k in range(N):
            for i in range(2):
                bound_keys[mpc.u_index(k, i)] = ("u", k, i)
        self.bound_keys = bound_keys

    def linearize(self, solution: ASVSolution, with_theta: bool = False) -> ASVLinearization:
        mpc = self.mpc
        t0 = perf_counter()
        out = self.fun(solution.z, solution.params, solution.lam_g)
        H, J = out[0].sparse(), out[1].sparse().tocsr()
        grad = np.asarray(out[2]).ravel()
        L_eta, g_eta = np.asarray(out[3]), np.asarray(out[4])
        L_theta, g_theta = np.asarray(out[5]), np.asarray(out[6])
        gval = np.asarray(self.gfun(solution.z, solution.params)).ravel()
        t1 = perf_counter()
        n_eq, n_z, z = mpc.n_eq, mpc.n_z, solution.z
        lam_g, lam_x = solution.lam_g, solution.lam_x
        tol = self.activity_tol
        # Interior-point output: classify by complementarity (multiplier vs slack);
        # both small means a weakly active constraint (strict complementarity fails).
        slack_g, mult_g = -gval[n_eq:], lam_g[n_eq:]
        finite_u, finite_l = np.isfinite(mpc.ubz), np.isfinite(mpc.lbz)
        slack_u = np.where(finite_u, mpc.ubz - z, np.inf)
        slack_l = np.where(finite_l, z - mpc.lbz, np.inf)
        if (np.any(np.maximum(slack_g, mult_g) < tol) or np.any(np.maximum(slack_u, lam_x) < tol)
                or np.any(np.maximum(slack_l, -lam_x) < tol)):
            return ASVLinearization(False, "weakly active constraint")
        active_g = np.flatnonzero(mult_g > slack_g)
        inactive_g = np.flatnonzero(mult_g <= slack_g)
        act_u = np.flatnonzero(finite_u & (lam_x > slack_u))
        act_l = np.flatnonzero(finite_l & (-lam_x > slack_l))
        in_u = np.flatnonzero(finite_u & (lam_x <= slack_u))
        in_l = np.flatnonzero(finite_l & (-lam_x <= slack_l))
        active_x = np.concatenate((act_u, act_l))
        signs_x = np.concatenate((np.ones(act_u.size), -np.ones(act_l.size)))
        n_ag, n_ax = active_g.size, active_x.size
        E = sparse.csr_matrix((np.ones(n_ax), (np.arange(n_ax), active_x)), shape=(n_ax, n_z))
        G = sparse.vstack((J[:n_eq], J[n_eq + active_g], E)).tocsc()
        K = sparse.bmat([[H, G.T], [G, None]], format="csc")
        station = grad + E.T @ lam_x[active_x]
        if np.linalg.norm(station, np.inf) > 1e-5 * (1 + np.linalg.norm(grad, np.inf)):
            return ASVLinearization(False, "branch stationarity check failed")
        try:
            lu = splinalg.splu(K)
        except RuntimeError:
            return ASVLinearization(False, "singular KKT matrix")
        n_par = L_eta.shape[1]
        rhs_eta = -np.vstack((L_eta, g_eta[:n_eq], g_eta[n_eq + active_g], np.zeros((n_ax, n_par))))
        domega = lu.solve(rhs_eta)
        t2 = perf_counter()
        dz = domega[:n_z]
        J_in = J[n_eq:]
        u_idx = [mpc.u_index(0, 0), mpc.u_index(0, 1)]
        rows = [dz[u_idx],
                -(J_in[inactive_g] @ dz + g_eta[n_eq + inactive_g]),
                -dz[in_u], dz[in_l],
                domega[n_z + n_eq: n_z + n_eq + n_ag],
                signs_x[:, None] * domega[n_z + n_eq + n_ag:]]
        values = np.concatenate((z[u_idx], slack_g[inactive_g], slack_u[in_u], slack_l[in_l],
                                 mult_g[active_g], signs_x * lam_x[active_x]))
        keys = ([("input", 0, 0), ("input", 0, 1)]
                + [("slack",) + self.ineq_keys[i] for i in inactive_g]
                + [("slack",) + self.bound_keys[i] + ("upper",) for i in in_u]
                + [("slack",) + self.bound_keys[i] + ("lower",) for i in in_l]
                + [("mult",) + self.ineq_keys[i] for i in active_g]
                + [("mult",) + self.bound_keys[i] + ("upper",) for i in act_u]
                + [("mult",) + self.bound_keys[i] + ("lower",) for i in act_l])
        lin = ASVLinearization(
            True, "valid", du_deta=dz[u_idx], signature=values, dpsi_deta=np.vstack(rows),
            row_keys=tuple(keys),
            active_keys=tuple(sorted(tuple(self.ineq_keys[i]) for i in active_g)
                              + sorted(self.bound_keys[i] + ("upper",) for i in act_u)
                              + sorted(self.bound_keys[i] + ("lower",) for i in act_l)),
            lu=lu, kkt_matrix=K,
            timing={"derivatives_ms": 1e3 * (t1 - t0), "factor_solve_ms": 1e3 * (t2 - t1)},
        )
        lin.F_theta = np.vstack((L_theta, g_theta[:n_eq], g_theta[n_eq + active_g],
                                 np.zeros((n_ax, L_theta.shape[1]))))
        P_u = np.zeros((2, K.shape[0]))
        P_u[0, u_idx[0]] = P_u[1, u_idx[1]] = 1.0
        lin.P_u = P_u
        return lin


def policy_jacobian(lin: ASVLinearization, fresh: bool = False):
    """J_theta = -P_u F_omega^{-1} F_theta (paper eq. policy_jacobian).

    ``fresh=False`` back-substitutes with the factorization already formed for
    the attention geometry; ``fresh=True`` refactorizes the same KKT matrix.
    Returns (J_theta, elapsed_ms); F_theta assembly is included in both timings.
    """
    started = perf_counter()
    rhs = -np.asarray(lin.F_theta, dtype=float)
    lu = splinalg.splu(lin.kkt_matrix) if fresh else lin.lu
    J = lin.P_u @ lu.solve(rhs)
    return J, 1e3 * (perf_counter() - started)
