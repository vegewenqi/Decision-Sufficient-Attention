"""Predictive keys/queries, matched-budget baselines, and Algorithm 1.

Hard retrieval only selects factors; selected factors keep their original
residuals and weights in the estimator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dsa.control import LinearMPC
from dsa.estimation import HistoryCache, LinearResidualFactors, QuadraticPrior, solve_estimate

from .certificate import OmissionCertificate, certificate_from_terms
from .geometry import DecisionGeometry, decision_geometry


@dataclass
class PredictiveGeometry:
    keys: np.ndarray  # whitened predictive keys xi_tilde^-, shape (count, p)
    geometry: DecisionGeometry

    def scores(self, rank: int) -> np.ndarray:
        """Cached relevance a_j(r) = ||Sigma_r V_r^T xi_j|| (paper eq. lagged_relevance)."""
        if not self.geometry.valid:
            return self.estimation_scores()
        g = self.geometry
        rank = min(rank, g.singular_values.size)
        return np.linalg.norm((self.keys @ g.Vt[:rank].T) * g.singular_values[:rank], axis=1)

    def estimation_scores(self) -> np.ndarray:
        """Est-k score ||xi_tilde_j^-||_2: same keys, no MPC query map."""
        return np.linalg.norm(self.keys, axis=1)


def top(scores: np.ndarray, excluded: np.ndarray, n: int) -> np.ndarray:
    """Deterministic top-n among non-excluded indices (ties: newer first)."""
    if n <= 0:
        return np.empty(0, dtype=np.intp)
    candidates = np.flatnonzero(~excluded)
    order = np.lexsort((-candidates, -scores[candidates]))
    return candidates[order[:n]]


def predictive_geometry(cache: HistoryCache, count: int, key_anchor, mpc: LinearMPC,
                        state, query_anchor, delta_u: float, reference=None) -> PredictiveGeometry:
    """Keys at the arrival anchor, query at the previously released estimate."""
    indices = np.arange(count)
    reference_w = cache.whitened_matrix(cache.reference_hessian(count))
    gradients_w = cache.whiten_dual(cache.surrogate(key_anchor, indices))
    keys = -np.linalg.solve(reference_w, gradients_w.T).T
    solution = mpc.solve(state, query_anchor, reference)
    geometry = decision_geometry(mpc, solution, cache.chol, delta_u)
    return PredictiveGeometry(keys, geometry)


@dataclass
class Round:
    rank: int
    support_size: int
    certificate: OmissionCertificate
    eta: np.ndarray
    input: np.ndarray


@dataclass
class Decision:
    support: np.ndarray
    eta: np.ndarray
    input: np.ndarray
    solution: object
    geometry: DecisionGeometry
    certificate: OmissionCertificate | None
    certified: bool
    rank: int
    rounds: list[Round] = field(default_factory=list)


def find_radius(terms_at, max_iterations: int = 30):
    """Smallest fixed-point radius with e_eta(R) <= R (any passing R is valid)."""
    radius = 0.0
    result = terms_at(radius)
    for _ in range(max_iterations):
        if not np.isfinite(result.e_eta):
            break
        radius = 1.02 * result.e_eta + 1e-12
        result = terms_at(radius)
        if result.selfconsistent:
            break
    return result


def certify(cache: HistoryCache, count: int, support: np.ndarray, estimate, geometry, rank: int,
            beta: float, radius_iterations: int = 30) -> OmissionCertificate:
    omitted = np.setdiff1d(np.arange(count), support, assume_unique=False)
    epsilon_opt = float(np.linalg.norm(cache.whiten_dual(estimate.gradient)))
    gradients_w = cache.whiten_dual(cache.surrogate(estimate.eta, omitted)) if omitted.size else np.zeros((0, cache.n_parameters))

    class _AtRadius:
        """Theorem 2 is applied with rho_SR := 1.001 R (verified when below 1/rho')."""

        def __init__(self, radius):
            self.valid, self.reason = geometry.valid, geometry.reason
            if geometry.valid:
                self.C, self.singular_values, self.Vt = geometry.C, geometry.singular_values, geometry.Vt
                self.rho_sr = min(geometry.rho_sr, 1.001 * radius + 1e-12)
                self.lipschitz_bound = lambda r: geometry.lipschitz_bound(self.rho_sr)

    reference_w = cache.whitened_matrix(cache.reference_hessian(count))

    def terms_at(radius):
        if not np.isfinite(radius) or radius > 1e6:
            radius = 1e6
        return certificate_from_terms(
            whitened_gradients=gradients_w,
            gradient_errors=cache.gradient_bounds(estimate.eta, radius, omitted),
            curvature_error=cache.curvature_bound(estimate.eta, radius, count),
            mu=cache.mu(count, estimate.eta, radius), whitened_reference=reference_w,
            epsilon_opt=epsilon_opt, geometry=_AtRadius(radius), rank=rank, radius=radius, beta=beta,
        )

    return find_radius(terms_at, radius_iterations)


def certify_expand(
    factors: LinearResidualFactors, prior: QuadraticPrior, cache: HistoryCache, count: int,
    mpc: LinearMPC, state, predictive: PredictiveGeometry, warm_eta, attention: dict,
    estimator: dict, reference=None,
) -> Decision:
    """Algorithm 1 with nested supports and a finite (rank, budget) schedule.

    Newly retrieved factors are re-anchored in the cache at the round's
    estimate (refresh-on-retrieval). The last schedule entry (-1) is the
    complete record; if even that is not certifiable the Full action is
    returned uncertified.
    """
    mandatory = np.arange(max(count - attention["mandatory"], 0), count)
    selected = np.zeros(count, dtype=bool)
    selected[mandatory] = True
    rounds: list[Round] = []
    q = predictive.keys.shape[1]
    for rank, budget in attention["schedule"]:
        rank = int(min(rank, q))
        target = count if budget < 0 else min(count, mandatory.size + budget)
        add = top(predictive.scores(rank), selected, target - int(selected.sum()))
        selected[add] = True
        support = np.flatnonzero(selected)
        estimate = solve_estimate(factors, prior, initial=warm_eta, indices=support,
                                  tolerance=estimator["tolerance"],
                                  max_iterations=estimator["max_iterations"])
        cache.store(support, estimate.eta)
        solution = mpc.solve(state, estimate.eta, reference)
        geometry = decision_geometry(mpc, solution, cache.chol, attention["delta_u"])
        certificate = certify(cache, count, support, estimate, geometry, rank, attention["beta"])
        rounds.append(Round(rank, support.size, certificate, estimate.eta.copy(),
                            solution.inputs[0].copy()))
        if certificate.passed or support.size == count:
            return Decision(support, estimate.eta.copy(), solution.inputs[0].copy(), solution,
                            geometry, certificate, certificate.passed, rank, rounds)
    raise RuntimeError("schedule must end with the complete record (budget -1)")
