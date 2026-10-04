"""Posterior omission certificate from the paper (Section IV)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dsa.estimation import CertifiedFactorCache, EstimateResult


@dataclass(frozen=True)
class OmissionCertificate:
    e_eta: float
    E: float
    terms: tuple[float, float, float, float]
    R: float
    selfconsistent: bool
    passed: bool
    reason: str
    gradient_error_sum: float
    curvature_error: float
    epsilon_rem: float

    @property
    def query_tail(self) -> float:
        return self.terms[0]

    @property
    def orthogonal_tail(self) -> float:
        return self.terms[1]

    @property
    def residual_term(self) -> float:
        return self.terms[2]

    @property
    def nonlinear_term(self) -> float:
        return self.terms[3]


def _omitted_mask(selected, n_factors):
    if selected is None:
        return np.zeros(n_factors, dtype=bool)
    selected = np.asarray(selected)
    if selected.ndim != 1:
        raise ValueError("selected must be a one-dimensional support or mask")
    if selected.dtype == np.bool_:
        if selected.shape != (n_factors,):
            raise ValueError("selected mask must have one entry per factor")
        return ~selected
    if selected.size == 0:
        return np.ones(n_factors, dtype=bool)
    if not np.issubdtype(selected.dtype, np.integer):
        raise ValueError("selected indices must be integers")
    if np.any(selected < 0) or np.any(selected >= n_factors):
        raise ValueError("selected index is outside the cache")
    if np.unique(selected).size != selected.size:
        raise ValueError("selected support cannot contain duplicates")
    omitted = np.ones(n_factors, dtype=bool)
    omitted[selected] = False
    return omitted


def omission_certificate(
    cache: CertifiedFactorCache,
    selected,
    estimate: EstimateResult,
    geometry,
    rank: int,
    radius: float,
    beta: float,
) -> OmissionCertificate:
    """Evaluate one declared radius/rank at the selected posterior solution.

    Geometry supplies ``valid``, ``reason``, ``C``, ``singular_values``, ``Vt``,
    ``rho_sr`` and ``lipschitz_bound(radius)``. Its metric and derivative must
    be frozen at ``estimate.eta``. This routine uses no full-factor solution,
    raw factors, or action-error measurements to construct the certificate.
    ``selected=None`` denotes all factors, as in the common estimator API.
    """
    radius, beta = float(radius), float(beta)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and nonnegative")
    if not np.isfinite(beta) or not 0 < beta < 1:
        raise ValueError("beta must lie strictly between zero and one")
    if not isinstance(rank, (int, np.integer)) or isinstance(rank, (bool, np.bool_)) or rank < 0:
        raise ValueError("rank must be a nonnegative integer")
    epsilon_opt = float(estimate.gradient_norm)
    if not np.isfinite(epsilon_opt) or epsilon_opt < 0:
        raise ValueError("the estimate stationarity bound must be finite and nonnegative")

    omitted = _omitted_mask(selected, cache.n_factors)
    cached_gradients = cache.surrogate(estimate.eta)[omitted]
    gradient_errors = cache.gradient_bounds(estimate.eta, radius)[omitted]
    return certificate_from_terms(
        whitened_gradients=cached_gradients, gradient_errors=gradient_errors,
        curvature_error=cache.curvature_bound(estimate.eta, radius), mu=cache.mu,
        whitened_reference=cache.reference_hessian, epsilon_opt=epsilon_opt,
        geometry=geometry, rank=rank, radius=radius, beta=beta,
    )


def certificate_from_terms(
    whitened_gradients, gradient_errors, curvature_error, mu, whitened_reference,
    epsilon_opt, geometry, rank, radius, beta,
) -> OmissionCertificate:
    """Paper eqs. (eta_bound), (key_error)-(influence_error), (omission_certificate).

    All vectors are in M_eta-whitened coordinates: ``whitened_gradients`` are
    L^{-1} d_tilde_j of the omitted factors, ``whitened_reference`` is B_hat.
    """
    cached_gradients = np.asarray(whitened_gradients, dtype=float)
    gradient_errors = np.asarray(gradient_errors, dtype=float)
    mu_hat = float(np.linalg.eigvalsh(whitened_reference)[0])
    gradient_error_sum = float(np.sum(gradient_errors))
    e_eta = float((
        epsilon_opt + np.linalg.norm(np.sum(cached_gradients, axis=0)) + gradient_error_sum
    ) / mu)
    key_errors = gradient_errors / mu + (
        curvature_error / (mu * mu_hat)
    ) * np.linalg.norm(cached_gradients, axis=1)
    epsilon_rem = float(epsilon_opt / mu + np.sum(key_errors))
    selfconsistent = bool(np.isfinite(e_eta) and e_eta <= radius)
    n_parameters = whitened_reference.shape[0]

    def result(terms, reason):
        E = float(sum(terms))
        return OmissionCertificate(
            e_eta=e_eta, E=E, terms=tuple(float(term) for term in terms), R=radius,
            selfconsistent=selfconsistent, passed=reason == "passed", reason=reason,
            gradient_error_sum=gradient_error_sum, curvature_error=curvature_error,
            epsilon_rem=epsilon_rem,
        )

    if not geometry.valid:
        return result((np.inf,) * 4, f"invalid_geometry: {geometry.reason}")
    C = np.asarray(geometry.C, dtype=float)
    singular_values = np.asarray(geometry.singular_values, dtype=float)
    Vt = np.asarray(geometry.Vt, dtype=float)
    if C.ndim != 2 or C.shape[1] != n_parameters:
        raise ValueError("geometry C must match the cache parameter dimension")
    if singular_values.ndim != 1 or singular_values.size != min(C.shape):
        raise ValueError("geometry must provide the complete compact singular spectrum")
    q = singular_values.size
    if Vt.ndim != 2 or Vt.shape[0] < q or Vt.shape[1] != n_parameters:
        raise ValueError("geometry Vt must contain all compact right singular vectors")
    if rank > q:
        raise ValueError("rank exceeds the available query directions")
    if (
        not np.all(np.isfinite(C)) or not np.all(np.isfinite(Vt))
        or not np.all(np.isfinite(singular_values)) or np.any(singular_values < 0)
        or np.any(np.diff(singular_values) > 0)
    ):
        raise ValueError("geometry must have finite ordered nonnegative singular values")

    keys = -np.linalg.solve(whitened_reference, cached_gradients.T).T if len(cached_gradients) else np.zeros((0, n_parameters))
    query_coordinates = keys @ Vt[:rank].T
    query_tail = float(np.sum(np.linalg.norm(
        query_coordinates * singular_values[:rank], axis=1
    )))
    orthogonal_keys = keys - query_coordinates @ Vt[:rank]
    sigma_next = float(singular_values[rank]) if rank < q else 0.0
    orthogonal_tail = sigma_next * float(np.sum(np.linalg.norm(orthogonal_keys, axis=1)))
    sigma_first = float(singular_values[0]) if q else 0.0
    residual_term = sigma_first * epsilon_rem
    leading_terms = (query_tail, orthogonal_tail, residual_term)

    rho_sr = float(geometry.rho_sr)
    if np.isnan(rho_sr) or radius >= rho_sr:
        return result((*leading_terms, np.inf), "outside_strong_regularity_radius")
    lipschitz = float(geometry.lipschitz_bound(radius))
    if not np.isfinite(lipschitz) or lipschitz < 0:
        return result((*leading_terms, np.inf), "invalid_lipschitz_bound")
    nonlinear_term = 0.5 * lipschitz * e_eta ** 2
    terms = (*leading_terms, nonlinear_term)
    E = float(sum(terms))
    if not np.isfinite(E) or not np.isfinite(curvature_error):
        return result(terms, "nonfinite_envelope")
    if not selfconsistent:
        return result(terms, "estimator_bound_exceeds_radius")
    if E >= 1.0 - beta:
        return result(terms, "decision_bound_exceeds_margin")
    return result(terms, "passed")
