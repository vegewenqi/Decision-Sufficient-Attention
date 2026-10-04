"""ASV history factors with ground-referenced velocity measurements.

The plant (paper eq. asv_model) uses the water-relative body velocity nu with
p_dot = R(psi) nu_12 + v_c. Navigation measures the ground-referenced body
velocity nu_g = nu + (R(psi)^T v_c, 0); a speed log, when available, measures
the water-relative surge u. Recovering nu from nu_g requires the current, so
each forward-Euler transition gives residual rows that are NONLINEAR in
eta = (v_cx, v_cy, d, kappa_L, kappa_R):

  r1 = (u+ - u) - k1 (kL TL + kR TR + m22 v r - d g_u(u))
  r2 = (v+ - v) - k2 (-m11 u r - d g_v(v))
  r3 = (r+ - r) - k3 (b (kR TR - kL TL) - (m22 - m11) u v - d g_r(r))
  r4 = u_log - u                      (only when the speed log is available)

with u = u_g - (cos psi v_cx + sin psi v_cy), v = v_g - (-sin psi v_cx + cos psi v_cy),
k_i = dt / m_ii and g_u(u) = (Xu + Xuu |u|_s) u. Rows are divided by their
noise scales. A block stacks `nt` transitions (4 nt rows).
"""

from __future__ import annotations

import numpy as np

from dsa.models.asv import ASVParameters

from .factors import LinearResidualFactors, _parameter_vector

N_ROWS = 4


def _sabs(x, eps):
    return np.sqrt(x * x + eps * eps)


class ASVRelativeFactors(LinearResidualFactors):
    """Growing store of nonlinear ASV factors with pseudo-Huber loss."""

    def __init__(self, capacity, block_transitions, par: ASVParameters, sigma, delta, region):
        self.par, self.nt = par, int(block_transitions)
        self.sigma = np.asarray(sigma, dtype=float)  # (4,) row noise scales
        self._count = 0
        cap = int(capacity)
        self._psi = np.zeros((cap, self.nt, 2))          # psi, psi_next
        self._nu = np.zeros((cap, self.nt, 2, 3))        # nu_g, nu_g_next
        self._T = np.zeros((cap, self.nt, 2))
        self._log = np.zeros((cap, self.nt))
        self._w = np.zeros((cap, self.nt, N_ROWS))
        self.loss, self.alpha, self.delta = "pseudo_huber", 0.25, float(delta)
        self.region = region
        self._row_constants()

    # ---- storage -----------------------------------------------------------
    @property
    def n_factors(self) -> int:
        return self._count

    @property
    def n_parameters(self) -> int:
        return 5

    @property
    def weights(self):
        return self._w[: self._count].reshape(self._count, -1)

    def append(self, psi, nu, thrust, u_log, weights):
        """One block: psi (nt,2), nu (nt,2,3), thrust (nt,2), u_log (nt,), weights (nt,4)."""
        k = self._count
        if k >= self._psi.shape[0]:
            raise ValueError("factor store capacity exceeded")
        self._psi[k], self._nu[k], self._T[k] = psi, nu, thrust
        self._log[k], self._w[k] = u_log, weights
        self._count += 1

    # ---- residual rows -----------------------------------------------------
    def rows(self, eta, indices, second=False):
        """Residuals (k,m), Jacobians (k,m,5) and optionally row Hessians (k,m,5,5)."""
        par, eps = self.par, self.par.abs_eps
        vx, vy, d, kL, kR = eta
        psi, nu, T = self._psi[indices], self._nu[indices], self._T[indices]
        c, s = np.cos(psi), np.sin(psi)                     # (k,nt,2)
        a_u = np.stack((-c, -s), axis=-1)                   # du/dvc (k,nt,2,2)
        a_v = np.stack((s, -c), axis=-1)
        u = nu[..., 0] - (c * vx + s * vy)                  # (k,nt,2): now / next
        v = nu[..., 1] - (-s * vx + c * vy)
        r = nu[..., 2]
        u0, v0, r0 = u[..., 0], v[..., 0], r[..., 0]
        su, sv, sr = _sabs(u0, eps), _sabs(v0, eps), _sabs(r0, eps)
        gu = (par.Xu + par.Xuu * su) * u0
        gv = (par.Yv + par.Yvv * sv) * v0
        gr = (par.Nr + par.Nrr * sr) * r0
        gu1 = par.Xu + par.Xuu * (su + u0 * u0 / su)
        gv1 = par.Yv + par.Yvv * (sv + v0 * v0 / sv)
        gu2 = par.Xuu * (3 * u0 / su - u0 ** 3 / su ** 3)
        gv2 = par.Yvv * (3 * v0 / sv - v0 ** 3 / sv ** 3)
        k1, k2, k3 = par.dt / par.m11, par.dt / par.m22, par.dt / par.m33
        b, dm = par.half_beam, par.m22 - par.m11
        TL, TR = T[..., 0], T[..., 1]
        shape = u0.shape
        R = np.zeros(shape + (N_ROWS,))
        J = np.zeros(shape + (N_ROWS, 5))
        R[..., 0] = (u[..., 1] - u0) - k1 * (kL * TL + kR * TR + par.m22 * v0 * r0 - d * gu)
        R[..., 1] = (v[..., 1] - v0) - k2 * (-par.m11 * u0 * r0 - d * gv)
        R[..., 2] = (r[..., 1] - r0) - k3 * (b * (kR * TR - kL * TL) - dm * u0 * v0 - d * gr)
        R[..., 3] = self._log[indices] - u0
        au0, au1, av0, av1 = a_u[..., 0, :], a_u[..., 1, :], a_v[..., 0, :], a_v[..., 1, :]
        J[..., 0, :2] = au1 - au0 - k1 * (par.m22 * r0[..., None] * av0 - d * gu1[..., None] * au0)
        J[..., 0, 2] = k1 * gu
        J[..., 0, 3], J[..., 0, 4] = -k1 * TL, -k1 * TR
        J[..., 1, :2] = av1 - av0 - k2 * (-par.m11 * r0[..., None] * au0 - d * gv1[..., None] * av0)
        J[..., 1, 2] = k2 * gv
        J[..., 2, :2] = k3 * dm * (v0[..., None] * au0 + u0[..., None] * av0)
        J[..., 2, 2] = k3 * gr
        J[..., 2, 3], J[..., 2, 4] = k3 * b * TL, -k3 * b * TR
        J[..., 3, :2] = -au0
        R /= self.sigma
        J /= self.sigma[:, None]
        k = len(np.atleast_1d(indices)) if not isinstance(indices, slice) else self._count
        R, J = R.reshape(k, -1), J.reshape(k, -1, 5)
        if not second:
            return R, J
        H = np.zeros(shape + (N_ROWS, 5, 5))
        H[..., 0, :2, :2] = k1 * d * gu2[..., None, None] * np.einsum("...i,...j->...ij", au0, au0)
        H[..., 0, :2, 2] = H[..., 0, 2, :2] = k1 * gu1[..., None] * au0
        H[..., 1, :2, :2] = k2 * d * gv2[..., None, None] * np.einsum("...i,...j->...ij", av0, av0)
        H[..., 1, :2, 2] = H[..., 1, 2, :2] = k2 * gv1[..., None] * av0
        H[..., 2, :2, :2] = k3 * dm * (np.einsum("...i,...j->...ij", au0, av0) + np.einsum("...i,...j->...ij", av0, au0))
        H /= self.sigma[:, None, None]
        return R, J, H.reshape(k, -1, 5, 5)

    def _row_constants(self):
        """Region-valid bounds (physical units) on ||Hess r_l|| and ||D^3 r_l|| per row type.

        Region: d <= d_max, |u|, |v| <= speed_max (checked online for each candidate ball).
        For f(x) = |x|_s x: sup f' <= 1 + 2 speed_max/... computed from the closed forms,
        sup |f''| <= 2, sup |f'''| <= 3/eps.
        """
        par, reg = self.par, self.region
        d_max, vmax, eps = reg["d_max"], reg["speed_max"], par.abs_eps
        k1, k2, k3 = par.dt / par.m11, par.dt / par.m22, par.dt / par.m33
        G1u = par.Xu + par.Xuu * 2 * np.sqrt(vmax ** 2 + eps ** 2)
        G1v = par.Yv + par.Yvv * 2 * np.sqrt(vmax ** 2 + eps ** 2)
        G2u, G2v = 2 * par.Xuu, 2 * par.Yvv
        G3u, G3v = 3 * par.Xuu / eps, 3 * par.Yvv / eps
        dm = abs(par.m22 - par.m11)
        hess = np.array([k1 * (d_max * G2u + G1u), k2 * (d_max * G2v + G1v), 2 * k3 * dm, 0.0])
        third = np.array([k1 * (d_max * G3u + 3 * G2u), k2 * (d_max * G3v + 3 * G2v), 0.0, 0.0])
        self.row_hessian_bound = np.tile(hess / self.sigma, self.nt)
        self.row_third_bound = np.tile(third / self.sigma, self.nt)

    # ---- loss --------------------------------------------------------------
    def factor_terms(self, eta, indices=None):
        eta = _parameter_vector(eta, 5)
        indices = np.arange(self._count) if indices is None else np.asarray(indices)
        R, J, H = self.rows(eta, indices, second=True)
        w = self._w[indices].reshape(len(indices), -1)
        value, first, second = self._residual_terms(R)
        values = np.sum(w * value, axis=1)
        grads = np.einsum("lm,lmp->lp", w * first, J)
        hess = np.einsum("lm,lmp,lmq->lpq", w * second, J, J) + np.einsum("lm,lmpq->lpq", w * first, H)
        return values, grads, hess

    def evaluate(self, eta, indices=None):
        values, grads, hess = self.factor_terms(eta, indices)
        return float(values.sum()), grads.sum(axis=0), hess.sum(axis=0)

    def _indices(self, indices):
        return np.arange(self._count) if indices is None else np.asarray(indices)
