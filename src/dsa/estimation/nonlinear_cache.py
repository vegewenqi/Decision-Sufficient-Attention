"""Certified affine gradient caches for pseudo-Huber factors with NONLINEAR residuals.

For phi_j = sum_l w_l rho(r_l(eta)), the third derivative is
  D^3 phi = sum_l w_l [rho''' J (x) J (x) J + 3 rho'' sym(J (x) D^2 r_l) + rho' D^3 r_l].
In M-whitened coordinates, with n_l = ||J_l(eta_bar)|| at the anchor, region bounds
h_l >= ||D^2 r_l||, t_l >= ||D^3 r_l||, and Delta_j = ||eta_hat - eta_bar_j||_M + R,
on the ball:  ||J_l|| <= Jbar_l = n_l + h_l Delta_j,  |rho'| <= min(delta, |r0_l| + n_l Delta_j + h_l Delta_j^2 / 2),
  T_j = sum_l w_l (K3 Jbar_l^3 + 3 Jbar_l h_l + rho'max_l t_l),
  ||grad phi_j - d_tilde_j|| <= T_j Delta_j^2 / 2,   ||Hess phi_j - H_j|| <= T_j Delta_j.
The curvature lower bound uses residual-binned Gauss-Newton information at the anchor,
minus the Jacobian-variation and residual-curvature terms.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from .factors import _parameter_vector
from .history_cache import HistoryCache


class NonlinearHistoryCache(HistoryCache):
    def __init__(self, factors, prior, metric, capacity):
        super().__init__(factors, prior, metric, capacity=capacity)
        m = factors.row_hessian_bound.size
        L = int(capacity)
        self._row_norms = np.zeros((L, m))
        self._row_residuals = np.zeros((L, m))
        self._row_weights = np.zeros((L, m))
        self._anchor_d = np.zeros(L)
        lam = float(np.max(np.linalg.eigvalsh(np.linalg.inv(self.metric))))
        self.h_w = factors.row_hessian_bound * lam
        self.t_w = factors.row_third_bound * lam ** 1.5
        self.sd_d = float(np.sqrt(np.linalg.inv(self.metric)[2, 2]))

    def store(self, indices, eta) -> None:
        indices = np.atleast_1d(np.asarray(indices, dtype=np.intp))
        if indices.size == 0:
            return
        eta = _parameter_vector(eta, 5)
        f = self.factors
        _, gradients, hessians = f.factor_terms(eta, indices)
        R, J = f.rows(eta, indices)
        w = f._w[indices].reshape(indices.size, -1)
        Jw = linalg.solve_triangular(self.chol, J.reshape(-1, 5).T, lower=True).T.reshape(J.shape)
        self.anchors[indices] = eta
        self.gradients[indices] = gradients
        self.hessians[indices] = hessians
        self._row_norms[indices] = np.linalg.norm(Jw, axis=2)
        self._row_residuals[indices] = np.abs(R)
        self._row_weights[indices] = w
        level = np.digitize(np.abs(R) / f.delta, self.bin_edges, right=True)
        for b in range(self.bin_edges.size):
            self._bin_info[indices, b] = np.einsum("lm,lmp,lmq->lpq", w * (level == b), J, J)
        self._quad_info[indices] = self._bin_info[indices].sum(axis=1)
        self._anchor_d[indices] = eta[2]
        self.cached[indices] = True
        self.raw_reads += indices.size

    def _third(self, delta, idx):
        n, r0, w = self._row_norms[idx], self._row_residuals[idx], self._row_weights[idx]
        D = delta[:, None]
        Jbar = n + self.h_w * D
        rho1 = np.minimum(self.factors.delta, r0 + n * D + 0.5 * self.h_w * D ** 2)
        return np.sum(w * (self.K3 * Jbar ** 3 + 3 * Jbar * self.h_w + rho1 * self.t_w), axis=1), Jbar, rho1

    def _in_region(self, center, radius):
        region = self.factors.region
        return center[2] + (radius + 1e-12) * self.sd_d <= region["d_max"]

    def gradient_bounds(self, center, radius, indices) -> np.ndarray:
        center = _parameter_vector(center, 5)
        indices = np.asarray(indices)
        if not self._in_region(center, radius):
            return np.full(indices.size, np.inf)
        delta = self._delta(center, radius, indices)
        T, _, _ = self._third(delta, indices)
        return 0.5 * T * delta ** 2

    def curvature_bound(self, center, radius, count) -> float:
        center = _parameter_vector(center, 5)
        if not self._in_region(center, radius):
            return np.inf
        idx = np.arange(count)
        delta = self._delta(center, radius, idx)
        T, _, _ = self._third(delta, idx)
        return float(np.sum(T * delta))

    def mu(self, count, center=None, radius=None) -> float:
        idx = np.arange(count)
        center = _parameter_vector(center, 5)
        delta = self._delta(center, radius, idx)
        _, Jbar, rho1 = self._third(delta, idx)
        reach = (self.bin_edges[None, :] * self.factors.delta
                 + np.max(Jbar, axis=1)[:, None] * delta[:, None])
        curvature = (1.0 + (reach / self.factors.delta) ** 2) ** -1.5
        info = self.prior.precision + np.einsum("lb,lbpq->pq", curvature, self._bin_info[idx])
        w, n = self._row_weights[idx], self._row_norms[idx]
        loss = np.sum(w * (2 * n * self.h_w * delta[:, None] + (self.h_w * delta[:, None]) ** 2 + rho1 * self.h_w))
        return float(np.linalg.eigvalsh(self.whitened_matrix(info))[0] - loss)
