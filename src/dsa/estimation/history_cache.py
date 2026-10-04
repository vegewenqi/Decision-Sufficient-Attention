"""Per-factor certified caches (quartic or pseudo-Huber loss) in a fixed metric M_eta.

Pseudo-Huber (paper appendix): q_j = (K3/2) sum_l w_l n_l^3, c_j = 0.

Each cached factor j stores its gradient and Hessian at its own anchor
eta_bar_j, plus two scalar envelope coefficients. Raw residual data are read
only when a factor is cached (on arrival) or refreshed (when it is retrieved
anyway); certification of omitted factors uses cache entries only.

With M = L L^T, whitened displacements are zeta = L^T d_eta and dual vectors
are whitened as L^{-1} g. For n_l = ||L^{-1} a_l|| and anchor residual r0_l,

    q_j = 3 alpha sum_l w_l n_l^3 |r0_l|,     c_j = alpha sum_l w_l n_l^4,

and with Delta_j = ||eta_hat - eta_bar_j||_M + R the quartic Taylor remainder
gives, uniformly on the M-ball of radius R around eta_hat,

    ||grad phi_j - d_tilde_j||_{M^-1} <= q_j Delta_j^2 + c_j Delta_j^3,
    ||L^{-1}(Hess phi_j - H_j) L^{-T}||_2 <= 2 q_j Delta_j + 3 c_j Delta_j^2.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from .factors import LinearResidualFactors, _parameter_vector
from .prior import QuadraticPrior


class HistoryCache:
    """Cache for a growing factor record; M_eta is fixed for the rollout."""

    def __init__(self, factors: LinearResidualFactors, prior: QuadraticPrior, metric, capacity=None):
        if factors.loss not in ("quartic", "pseudo_huber"):
            raise ValueError("analytic envelopes are derived for the quartic and pseudo-Huber losses")
        if factors.n_parameters != prior.n_parameters:
            raise ValueError("factors and prior must have the same parameter dimension")
        metric = np.asarray(metric, dtype=float)
        p = factors.n_parameters
        if metric.shape != (p, p):
            raise ValueError("metric must be a (p, p) matrix")
        self.factors, self.prior = factors, prior
        self.metric = 0.5 * (metric + metric.T)
        self.chol = np.linalg.cholesky(self.metric)  # M = L L^T
        L = factors.weights.shape[0] if capacity is None else int(capacity)
        m = factors.weights.shape[1]
        self.cached = np.zeros(L, dtype=bool)
        self.anchors = np.zeros((L, p))
        self.gradients = np.zeros((L, p))
        self.hessians = np.zeros((L, p, p))
        self.quadratic = np.zeros(L)
        self._cubic = np.zeros(L)
        self._quad_info = np.zeros((L, p, p))  # Gauss-Newton information sum_l w a a^T
        self._row_norms = np.zeros((L, m))     # n_l = ||L^{-1} a_l||
        self._row_residuals = np.zeros((L, m))  # |r0_l| at the anchor
        self._row_weights = np.zeros((L, m))
        if factors.loss == "pseudo_huber":
            # K3 = sup |rho^(3)| for rho(s) = delta^2 (sqrt(1+(s/delta)^2) - 1)
            self.K3 = 3.0 * (0.8 ** 2.5) / (2.0 * factors.delta)
            self.bin_edges = np.array([0.5, 1.0, 1.5, 2.5])
            self._bin_info = np.zeros((L, self.bin_edges.size, p, p))
        self.raw_reads = 0

    @property
    def n_parameters(self) -> int:
        return self.factors.n_parameters

    def store(self, indices, eta) -> None:
        """Read raw blocks once and (re)anchor their caches at ``eta``."""
        indices = np.atleast_1d(np.asarray(indices, dtype=np.intp))
        if indices.size == 0:
            return
        eta = _parameter_vector(eta, self.n_parameters)
        f = self.factors
        A, b, w = f.A[indices], f.b[indices], f.weights[indices]
        _, gradients, hessians = f.factor_terms(eta, indices)
        residuals = np.einsum("lmp,p->lm", A, eta) - b
        p = self.n_parameters
        n_rows = np.linalg.norm(
            linalg.solve_triangular(self.chol, A.reshape(-1, p).T, lower=True), axis=0
        ).reshape(A.shape[:2])
        self.anchors[indices] = eta
        self.gradients[indices] = gradients
        self.hessians[indices] = hessians
        if f.loss == "pseudo_huber":
            # Inlier Gauss-Newton information (|r0| <= inlier_scale * delta); the
            # remaining rows contribute nonnegative curvature that is dropped.
            # Information binned by anchor residual |r0| (bin edges in units of delta).
            level = np.digitize(np.abs(residuals) / f.delta, self.bin_edges, right=True)
            for b in range(self.bin_edges.size):
                self._bin_info[indices, b] = np.einsum("lm,lmp,lmq->lpq", w * (level == b), A, A)
            self._quad_info[indices] = self._bin_info[indices].sum(axis=1)
        else:
            self._quad_info[indices] = np.einsum("lm,lmp,lmq->lpq", w, A, A)
        self._row_norms[indices] = n_rows
        self._row_residuals[indices] = np.abs(residuals)
        self._row_weights[indices] = w
        if f.loss == "quartic":
            self.quadratic[indices] = 3.0 * f.alpha * np.sum(w * n_rows ** 3 * np.abs(residuals), axis=1)
            self._cubic[indices] = f.alpha * np.sum(w * n_rows ** 4, axis=1)
        else:
            self.quadratic[indices] = 0.5 * self.K3 * np.sum(w * n_rows ** 3, axis=1)
        self.cached[indices] = True
        self.raw_reads += indices.size

    # ---- metric helpers ---------------------------------------------------
    def whiten_dual(self, vectors):
        """L^{-1} g for gradients stored as rows or a single vector."""
        vectors = np.asarray(vectors, dtype=float)
        return linalg.solve_triangular(self.chol, vectors.T, lower=True).T

    def norm(self, displacement) -> np.ndarray:
        """||d||_M for rows or a vector."""
        return np.linalg.norm(np.asarray(displacement) @ self.chol, axis=-1)

    def whitened_matrix(self, H):
        left = linalg.solve_triangular(self.chol, H, lower=True)
        return linalg.solve_triangular(self.chol, left.T, lower=True).T

    # ---- aggregates over an available prefix ------------------------------
    def _available(self, count):
        if not np.all(self.cached[:count]):
            raise ValueError("every available factor must be cached before certification")
        return slice(0, count)

    def mu(self, count, center=None, radius=None) -> float:
        """Curvature lower bound of the full objective in M.

        Quartic: global (the quartic term only adds curvature). Pseudo-Huber:
        valid on the ball B(center, radius), using rho''(s) = (1+(s/delta)^2)^(-3/2)
        decreasing in |s| and |r_l| <= |r0_l| + n_l Delta_j on that ball.
        """
        idx = self._available(count)
        if self.factors.loss == "quartic":
            info = self.prior.precision + np.sum(self._quad_info[idx], axis=0)
        else:
            delta = self._delta(center, radius, np.arange(count))
            # On the ball a row in bin b has |r| <= edge_b*delta + n_l Delta_j; rho'' decreases in |r|.
            reach = (self.bin_edges[None, :] * self.factors.delta
                     + np.max(self._row_norms[idx], axis=1)[:, None] * delta[:, None])
            curvature = (1.0 + (reach / self.factors.delta) ** 2) ** -1.5
            info = self.prior.precision + np.einsum("lb,lbpq->pq", curvature, self._bin_info[idx])
        return float(np.linalg.eigvalsh(self.whitened_matrix(info))[0])

    def reference_hessian(self, count) -> np.ndarray:
        return self.prior.precision + np.sum(self.hessians[self._available(count)], axis=0)

    def surrogate(self, eta, indices) -> np.ndarray:
        eta = _parameter_vector(eta, self.n_parameters)
        displacement = eta - self.anchors[indices]
        return self.gradients[indices] + np.einsum("lpq,lq->lp", self.hessians[indices], displacement)

    def _delta(self, center, radius, indices):
        center = _parameter_vector(center, self.n_parameters)
        return self.norm(center - self.anchors[indices]) + float(radius)

    def gradient_bounds(self, center, radius, indices) -> np.ndarray:
        delta = self._delta(center, radius, indices)
        return self.quadratic[indices] * delta ** 2 + self._cubic[indices] * delta ** 3

    def curvature_bound(self, center, radius, count) -> float:
        indices = np.arange(count)
        delta = self._delta(center, radius, indices)
        return float(np.sum(2.0 * self.quadratic[indices] * delta + 3.0 * self._cubic[indices] * delta ** 2))
