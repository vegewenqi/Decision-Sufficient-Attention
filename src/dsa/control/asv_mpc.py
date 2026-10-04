"""Nonlinear ASV MPC in CasADi/IPOPT (multiple shooting, forward Euler).

Decision z = (X_0..X_N, U_0..U_{N-1}). Parameters
  P = (x0, eta, reference (N+1)x(p_x, p_y, psi, u), channel Nx(n_x, n_y, c, h), theta)
with theta = (q_pos, q_psi, q_u, r_T) the MPC performance weights.
Inequalities g(z) <= 0 are the channel half-planes |n_k^T p_k - c_k| <= h_k;
speed, yaw-rate and thrust limits are simple variable bounds. The symbolic
problem is kept so that stage 4 can assemble the selected-branch KKT matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import casadi as ca
import numpy as np

from dsa.models.asv import ASVParameters, N_ETA, N_U, N_X, Route, coriolis, drag_basis, thrust_columns, unwrap_near

N_THETA = 4


def casadi_step(x, f, eta, par: ASVParameters):
    psi, nu = x[2], x[3:6]
    c, s = ca.cos(psi), ca.sin(psi)
    drag = drag_basis(nu, par, lib=ca)
    cor = coriolis(nu, par)
    left, right = thrust_columns(f, par)
    mass = par.mass
    nxt = [x[0] + par.dt * (c * nu[0] - s * nu[1] + eta[0]),
           x[1] + par.dt * (s * nu[0] + c * nu[1] + eta[1]),
           psi + par.dt * nu[2]]
    for i in range(3):
        force = eta[3] * left[i] + eta[4] * right[i] - cor[i] - eta[2] * drag[i]
        nxt.append(nu[i] + par.dt * force / mass[i])
    return ca.vertcat(*nxt)


@dataclass
class ASVSolution:
    z: np.ndarray
    lam_g: np.ndarray
    lam_x: np.ndarray
    states: np.ndarray
    inputs: np.ndarray
    objective: float
    status: str
    success: bool
    solve_time: float
    params: np.ndarray


class ASVMPC:
    def __init__(self, config: dict):
        self.par = ASVParameters.from_config(config["vessel"])
        mpc = config["mpc"]
        self.cfg = mpc
        N = self.N = int(mpc["horizon"])
        X = ca.SX.sym("X", N_X, N + 1)
        U = ca.SX.sym("U", N_U, N)
        x0 = ca.SX.sym("x0", N_X)
        eta = ca.SX.sym("eta", N_ETA)
        ref = ca.SX.sym("ref", 4, N + 1)
        chan = ca.SX.sym("chan", 4, N)
        theta = ca.SX.sym("theta", N_THETA)
        t_scale = mpc["thrust_max"]
        cost = 0
        eq = [X[:, 0] - x0]
        ineq = []
        for k in range(N + 1):
            weight = mpc["terminal_factor"] if k == N else 1.0
            dp = X[0:2, k] - ref[0:2, k]
            cost += weight * (theta[0] * ca.dot(dp, dp)
                              + theta[1] * 2 * (1 - ca.cos(X[2, k] - ref[2, k]))
                              + theta[2] * (X[3, k] - ref[3, k]) ** 2
                              + mpc["q_sway"] * X[4, k] ** 2 + mpc["q_yaw_rate"] * X[5, k] ** 2)
            if k < N:
                cost += theta[3] * ca.dot(U[:, k], U[:, k]) / t_scale ** 2
                if k > 0:
                    dU = U[:, k] - U[:, k - 1]
                    cost += mpc["r_dT"] * ca.dot(dU, dU) / t_scale ** 2
                eq.append(X[:, k + 1] - casadi_step(X[:, k], U[:, k], eta, self.par))
                lateral = chan[0, k] * X[0, k + 1] + chan[1, k] * X[1, k + 1] - chan[2, k]
                ineq += [lateral - chan[3, k], -lateral - chan[3, k]]
        self.z = ca.veccat(X, U)
        self.p = ca.vertcat(x0, eta, ca.vec(ref), ca.vec(chan), theta)
        self.n_eq = N_X * (N + 1)
        self.n_ineq = len(ineq)
        self.g = ca.vertcat(*eq, *ineq)
        self.cost = cost
        self.slices = {"x0": slice(0, N_X), "eta": slice(N_X, N_X + N_ETA)}
        start = N_X + N_ETA
        self.slices["ref"] = slice(start, start + 4 * (N + 1))
        start += 4 * (N + 1)
        self.slices["chan"] = slice(start, start + 4 * N)
        start += 4 * N
        self.slices["theta"] = slice(start, start + N_THETA)
        self.n_p = start + N_THETA
        self.n_z = N_X * (N + 1) + N_U * N
        lbx = np.full((N_X, N + 1), -np.inf)
        ubx = np.full((N_X, N + 1), np.inf)
        lbx[3, 1:], ubx[3, 1:] = mpc["speed_min"], mpc["speed_max"]
        lbx[5, 1:], ubx[5, 1:] = -mpc["yaw_rate_max"], mpc["yaw_rate_max"]
        lbu = np.full((N_U, N), mpc["thrust_min"])
        ubu = np.full((N_U, N), mpc["thrust_max"])
        self.lbz = np.concatenate((lbx.ravel(order="F"), lbu.ravel(order="F")))
        self.ubz = np.concatenate((ubx.ravel(order="F"), ubu.ravel(order="F")))
        self.lbg = np.concatenate((np.zeros(self.n_eq), np.full(self.n_ineq, -np.inf)))
        self.ubg = np.zeros(self.n_eq + self.n_ineq)
        options = {"ipopt.print_level": 0, "print_time": False, "ipopt.tol": mpc["solver_tolerance"],
                   "ipopt.acceptable_tol": 1e-6, "ipopt.max_iter": 300,
                   "ipopt.warm_start_init_point": "yes", "ipopt.mu_init": 1e-3,
                   "ipopt.warm_start_bound_push": 1e-8, "ipopt.warm_start_mult_bound_push": 1e-8}
        self.solver = ca.nlpsol("asv_mpc", "ipopt", {"x": self.z, "p": self.p, "f": cost, "g": self.g}, options)
        self.theta = np.asarray(mpc["theta"], float)
        self._warm = None

    def x_index(self, k, i):
        return k * N_X + i

    def u_index(self, k, i):
        return N_X * (self.N + 1) + k * N_U + i

    def parameters(self, x0, eta, ref, chan, theta=None):
        p = np.zeros(self.n_p)
        p[self.slices["x0"]] = x0
        p[self.slices["eta"]] = eta
        p[self.slices["ref"]] = np.asarray(ref).T.ravel(order="F")
        p[self.slices["chan"]] = np.asarray(chan).T.ravel(order="F")
        p[self.slices["theta"]] = self.theta if theta is None else theta
        return p

    def initial_guess(self, x0, ref):
        X = np.tile(np.asarray(x0, float)[:, None], (1, self.N + 1))
        X[0:2] = ref[:, 0:2].T
        X[2] = ref[:, 2]
        X[3] = ref[:, 3]
        U = np.full((N_U, self.N), 0.5 * self.cfg["thrust_max"] * 0.5)
        return np.concatenate((X.ravel(order="F"), U.ravel(order="F")))

    def solve(self, x0, eta, ref, chan, theta=None, warm=None) -> ASVSolution:
        p = self.parameters(x0, eta, ref, chan, theta)
        args = {"p": p, "lbx": self.lbz, "ubx": self.ubz, "lbg": self.lbg, "ubg": self.ubg}
        start = warm if warm is not None else self._warm
        if start is None:
            args["x0"] = self.initial_guess(x0, ref)
        else:
            args["x0"], args["lam_g0"], args["lam_x0"] = start
        started = perf_counter()
        out = self.solver(**args)
        elapsed = perf_counter() - started
        stats = self.solver.stats()
        z = np.asarray(out["x"]).ravel()
        lam_g, lam_x = np.asarray(out["lam_g"]).ravel(), np.asarray(out["lam_x"]).ravel()
        X = z[: N_X * (self.N + 1)].reshape(self.N + 1, N_X)
        U = z[N_X * (self.N + 1):].reshape(self.N, N_U)
        return ASVSolution(z, lam_g, lam_x, X, U, float(out["f"]), stats["return_status"],
                           bool(stats["success"]), elapsed, p)

    def remember(self, solution: ASVSolution) -> None:
        """Shift the accepted solution one stage as the next warm start."""
        N = self.N
        X, U = solution.states, solution.inputs
        Xs = np.vstack((X[1:], X[-1:]))
        Us = np.vstack((U[1:], U[-1:]))
        z = np.concatenate((Xs.ravel(), Us.ravel()))
        lam_g = solution.lam_g.copy()
        lam_x = solution.lam_x.copy()
        self._warm = (z, lam_g, lam_x)


def reference_window(route: Route, position, heading, s_guess, speed, horizon, dt):
    """Progress-based reference: positions along the centerline at nominal speed."""
    s_now = route.project(position, s_guess)
    s = np.empty(horizon + 1)
    s[0] = s_now
    for k in range(horizon):
        v = route.speed(s[k])
        s[k + 1] = s[k] + (speed if np.isnan(v) else v) * dt
    speeds = np.nan_to_num(route.speed(s), nan=speed)
    points, headings, widths = route.sample(s)
    headings = unwrap_near(headings, heading)
    headings = np.unwrap(headings)
    ref = np.column_stack((points, headings, speeds))
    normals = np.column_stack((-np.sin(headings), np.cos(headings)))
    chan = np.column_stack((normals[1:], np.sum(normals[1:] * points[1:], axis=1), widths[1:]))
    return ref, chan, s_now
