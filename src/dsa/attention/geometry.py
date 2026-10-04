"""Decision signature, normalized operator and KKT perturbation bounds.

For the uncondensed linear MPC with a fixed active set, the selected-branch
KKT system is K(eta) omega = r with K affine in eta and r independent of eta:

    K(eta) = K_hat + sum_q zeta_q Ktil_q,   zeta = L^T (eta - eta_hat),

so omega*(zeta) = (I + E(zeta))^{-1} omega_hat with E(zeta) = sum_q zeta_q X_q,
X_q = K_hat^{-1} Ktil_q, and the signature Psi = S omega + const is affine.

Spectral norms of X_q are dominated by the poorly scaled multiplier block, so
all perturbation bounds use a weighted max-norm ||v||_w = max_i |v_i|/w_i with
w = (I - P/rho')^{-1}(|omega_hat| + eps), P = sum_q |X_q| entrywise, and
rho' = 2 rho(P). Then ||E(zeta)||_w <= rho' ||zeta||_2 and ||omega_hat||_w <= 1.
For theta = R rho' < 1 the KKT matrix is nonsingular on the whitened ball
(strong-regularity radius 1/rho'), and with beta = || |W S| w ||_2,

    L_C(R) <= min{ 2 beta rho'^2 ||omega_hat||_w / (1-theta)^3,
                   ||W S D^2 omega*(0)|| + 6 R beta rho'^3 ||omega_hat||_w / (1-theta)^4 },

from D^2 omega* = sum Rv X Rv X omega*, D^3 omega* = -sum Rv X Rv X Rv X omega*,
Rv = (I+E)^{-1}, ||Rv||_w <= 1/(1-theta), ||omega*||_w <= ||omega_hat||_w/(1-theta).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import linalg

from dsa.control import LinearMPC, MPCSensitivity, MPCSolution


@dataclass
class DecisionGeometry:
    valid: bool
    reason: str
    C: np.ndarray | None = None
    singular_values: np.ndarray | None = None
    Vt: np.ndarray | None = None
    rho_inverse: float = np.inf  # 1/rho; any radius below it is strongly regular
    n_inputs: int = 0
    margins: np.ndarray | None = None
    signature: np.ndarray | None = None  # Psi(eta_hat), unnormalized
    weights: np.ndarray | None = None  # diagonal of M_Psi^{1/2}
    active_keys: tuple = ()
    sensitivity: MPCSensitivity | None = field(default=None, repr=False)
    _second: float = 0.0
    _third_coeff: tuple = (0.0, 0.0, 0.0)

    @property
    def rho_sr(self) -> float:
        return self.rho_inverse

    def lipschitz_bound(self, radius: float) -> float:
        rho, beta, omega_w = self._third_coeff
        theta = radius * rho
        if theta >= 1.0:
            return np.inf
        direct = 2.0 * beta * rho ** 2 * omega_w / (1.0 - theta) ** 3
        taylor = self._second + 6.0 * radius * beta * rho ** 3 * omega_w / (1.0 - theta) ** 4
        return float(min(direct, taylor))


def _parameter_matrices(mpc: LinearMPC, n_active: int) -> list[np.ndarray]:
    """K_p = [[0, G_p^T], [G_p, 0]], G_p = dG/deta_p (dynamics rows only)."""
    n = mpc._nvar + mpc._neq + n_active
    out = []
    for direction in mpc.A_directions:
        G = np.zeros((mpc._neq + n_active, mpc._nvar))
        for k in range(mpc.horizon):
            rows = slice((k + 1) * mpc.nx, (k + 2) * mpc.nx)
            cols = slice(k * mpc.nx, (k + 1) * mpc.nx)
            G[rows, cols] = -direction
        K = np.zeros((n, n))
        K[mpc._nvar:, : mpc._nvar] = G
        K[: mpc._nvar, mpc._nvar:] = G.T
        out.append(K)
    return out


def signature_selector(mpc: LinearMPC, sensitivity: MPCSensitivity):
    """Rows S with Psi = S omega + const, and Psi(eta_hat) itself."""
    n_active = len(sensitivity.active_set)
    n = mpc._nvar + mpc._neq + n_active
    rows, values = [], []
    for i in range(mpc.nu):
        row = np.zeros(n)
        row[mpc._nstate + i] = 1.0
        rows.append(row)
    for bound, slack in zip(sensitivity.inactive_set, sensitivity.inactive_slacks):
        row = np.zeros(n)
        row[bound.variable_index] = -bound.sign
        rows.append(row)
        values.append(slack)
    for index, multiplier in enumerate(sensitivity.active_multipliers):
        row = np.zeros(n)
        row[mpc._nvar + mpc._neq + index] = 1.0
        rows.append(row)
        values.append(multiplier)
    return np.vstack(rows), np.asarray(values, dtype=float)


def decision_geometry(
    mpc: LinearMPC, solution: MPCSolution, metric_chol: np.ndarray, delta_u: float,
    margin_fraction: float = 1.0,
) -> DecisionGeometry:
    """Posterior (or predictive) geometry at a solved MPC point.

    Margins are m = margin_fraction * gamma(eta_hat) (paper eq. barrier_margins).
    """
    sensitivity = mpc.linearize(solution)
    if not sensitivity.supported:
        return DecisionGeometry(False, sensitivity.reason or "unsupported", sensitivity=sensitivity)
    S, gamma = signature_selector(mpc, sensitivity)
    if gamma.size and np.min(gamma) <= 0:
        return DecisionGeometry(False, "nonpositive decision margin", sensitivity=sensitivity)
    margins = margin_fraction * gamma
    weights = np.concatenate((np.full(mpc.nu, 1.0 / delta_u), 1.0 / margins))
    WS = weights[:, None] * S
    domega = sensitivity.domega_deta  # (n, p)
    whiten = linalg.solve_triangular(metric_chol, np.eye(metric_chol.shape[0]), lower=True)  # L^{-1}
    C = WS @ domega @ whiten.T  # times L^{-T}
    _, singular, Vt = np.linalg.svd(C, full_matrices=False)

    K_hat = sensitivity.kkt
    Kp = _parameter_matrices(mpc, len(sensitivity.active_set))
    Ktil = [sum(whiten.T[p, q] * Kp[p] for p in range(len(Kp))) for q in range(len(Kp))]
    X = [K_hat.solve(K) for K in Ktil]
    omega_hat = np.concatenate((solution.primal, solution.constraint_dual[: mpc._neq],
                                sensitivity.active_multipliers))
    P = sum(np.abs(Xq) for Xq in X)
    rho = 2.0 * max(float(np.max(np.abs(np.linalg.eigvals(P)))), 1e-12)
    floor = 1e-6 * max(float(np.max(np.abs(omega_hat))), 1e-12)
    w = np.linalg.solve(np.eye(P.shape[0]) - P / rho, np.abs(omega_hat) + floor)
    if np.any(w <= 0) or not np.all(np.isfinite(w)):
        return DecisionGeometry(False, "weighted perturbation norm unavailable", sensitivity=sensitivity)
    # Validate the weighted-norm contraction actually used in the bounds.
    rho = max(rho, float(np.max(P @ w / w)))
    beta = float(np.linalg.norm(np.abs(WS) @ w))
    omega_w = float(np.max(np.abs(omega_hat) / w))
    # Second derivative at the center: D2[a,b] = X_b Domega[a] ... computed exactly.
    D1 = [-(X[q] @ omega_hat) for q in range(len(X))]  # whitened first derivatives
    second_sq = 0.0
    for a in range(len(X)):
        for b in range(len(X)):
            D2 = -(X[a] @ D1[b]) - (X[b] @ D1[a])
            second_sq += float(np.sum((WS @ D2) ** 2))
    return DecisionGeometry(
        True, "valid", C=C, singular_values=singular, Vt=Vt,
        rho_inverse=1.0 / rho if rho > 0 else np.inf, n_inputs=mpc.nu, margins=margins,
        signature=np.concatenate((solution.inputs[0], gamma)), weights=weights,
        active_keys=tuple((b.kind, b.stage, b.component, b.side) for b in sensitivity.active_set),
        sensitivity=sensitivity, _second=float(np.sqrt(second_sq)),
        _third_coeff=(rho, beta, omega_w),
    )


def continuation_signature(mpc: LinearMPC, solution: MPCSolution, geometry: DecisionGeometry, eta):
    """Same-branch fixed-active-set continuation Psi(eta) (offline audit)."""
    sensitivity = geometry.sensitivity
    eta = np.asarray(eta, dtype=float)
    equality = mpc._constraints_at(eta)[: mpc._neq].toarray()
    active_gradient = np.zeros((len(sensitivity.active_set), mpc._nvar))
    bounds_rhs = np.zeros(len(sensitivity.active_set))
    for index, bound in enumerate(sensitivity.active_set):
        active_gradient[index, bound.variable_index] = bound.sign
        bounds_rhs[index] = bound.sign * bound.bound
    G = np.vstack((equality, active_gradient))
    n_c = G.shape[0]
    K = np.block([[mpc._P_dense, G.T], [G, np.zeros((n_c, n_c))]])
    q = np.zeros(mpc._nvar)
    q[: mpc._nstate] = -2.0 * (mpc._state_weight @ solution.reference.ravel())
    b_eq = np.zeros(mpc._neq)
    b_eq[: mpc.nx] = solution.initial_state
    omega = np.linalg.solve(K, np.concatenate((-q, b_eq, bounds_rhs)))
    S, _ = signature_selector(mpc, sensitivity)
    const = np.concatenate((np.zeros(mpc.nu),
                            [b.sign * b.bound for b in sensitivity.inactive_set],
                            np.zeros(len(sensitivity.active_set))))
    return S @ omega + const, omega
