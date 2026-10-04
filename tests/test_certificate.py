"""Analytic envelope and posterior certificate checks, including no raw reads."""

from types import SimpleNamespace

import numpy as np
import pytest

from dsa.attention.certificate import omission_certificate
from dsa.estimation import (
    CertifiedFactorCache, EstimateResult, LinearResidualFactors, QuadraticPrior,
    solve_estimate,
)


def geometry_for(C, lipschitz=0.0, rho_sr=2.0):
    C = np.asarray(C, dtype=float)
    _, singular_values, Vt = np.linalg.svd(C, full_matrices=False)
    return SimpleNamespace(
        valid=True, reason="valid", C=C, singular_values=singular_values,
        Vt=Vt, rho_sr=rho_sr, lipschitz_bound=lambda radius: lipschitz,
    )


def test_quartic_envelopes_cover_off_anchor_block_gradients_and_full_curvature():
    rng = np.random.default_rng(13)
    factors = LinearResidualFactors(
        rng.normal(size=(6, 3, 2)), rng.normal(size=(6, 3)),
        weights=rng.uniform(0.2, 2.0, size=(6, 3)), alpha=0.4,
    )
    prior = QuadraticPrior(np.zeros(2), np.diag([1.2, 2.0]))
    anchor, center, radius = np.array([0.1, -0.2]), np.array([0.3, 0.1]), 0.25
    cache = CertifiedFactorCache.from_factors(factors, prior, anchor)
    gradient_bounds = cache.gradient_bounds(center, radius)
    curvature_bound = cache.curvature_bound(center, radius)
    assert cache.mu > np.linalg.eigvalsh(prior.precision)[0]
    expected_quadratic_hessian = prior.precision + np.einsum(
        "lm,lmp,lmq->pq", factors.weights, factors.A, factors.A
    )
    np.testing.assert_allclose(cache.mu, np.linalg.eigvalsh(expected_quadratic_hessian)[0])
    for _ in range(30):
        direction = rng.normal(size=2)
        point = center + radius * direction / np.linalg.norm(direction)
        _, gradients, hessians = factors.factor_terms(point)
        errors = np.linalg.norm(gradients - cache.surrogate(point), axis=1)
        assert np.all(errors <= gradient_bounds + 1e-12)
        full_hessian = prior.precision + np.sum(hessians, axis=0)
        assert np.linalg.norm(full_hessian - cache.reference_hessian, 2) <= curvature_bound + 1e-12
        assert np.linalg.eigvalsh(full_hessian)[0] >= cache.mu - 1e-12


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_tails_use_sum_of_norms_even_when_omitted_gradients_cancel(rank):
    factors = LinearResidualFactors(
        np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([-1.0, 1.0, 0.0])
    )
    prior = QuadraticPrior(np.zeros(2), np.eye(2))
    cache = CertifiedFactorCache.from_factors(factors, prior, np.zeros(2))
    estimate = solve_estimate(factors, prior, indices=[2])
    result = omission_certificate(
        cache, [2], estimate, geometry_for(np.diag([0.2, 0.1])), rank, 0.0, 0.1
    )
    assert result.passed
    assert result.e_eta == 0.0
    # Opposite keys cancel as a vector sum, but the paper's tails cannot cancel.
    expected = 2.0 * 0.2 * 1.25 / 4.5
    np.testing.assert_allclose(result.E, expected)
    if rank == 0:
        assert result.query_tail == 0.0
        np.testing.assert_allclose(result.orthogonal_tail, expected)
    else:
        np.testing.assert_allclose(result.query_tail, expected)
        assert result.orthogonal_tail == 0.0


def test_posterior_certificate_covers_actual_error_without_raw_access(monkeypatch):
    factors = LinearResidualFactors(
        np.array([[1.0, 0.0], [0.0, 1.0], [0.3, 0.2], [0.1, -0.2]]),
        np.array([0.1, -0.1, 0.05, -0.02]), alpha=0.1,
    )
    prior = QuadraticPrior(np.zeros(2), np.eye(2))
    cache = CertifiedFactorCache.from_factors(factors, prior, np.zeros(2))
    selected = np.array([0, 1])
    estimate = solve_estimate(factors, prior, indices=selected)
    full = solve_estimate(factors, prior)
    geometry = geometry_for(np.diag([0.5, 0.2]), lipschitz=0.1)

    def reject_raw_read(*args, **kwargs):
        raise AssertionError("certification must not read raw factors")

    monkeypatch.setattr(factors, "evaluate", reject_raw_read)
    monkeypatch.setattr(factors, "factor_terms", reject_raw_read)
    monkeypatch.setattr(factors, "A", None)
    monkeypatch.setattr(factors, "b", None)
    monkeypatch.setattr(factors, "weights", None)
    result = omission_certificate(cache, selected, estimate, geometry, 1, 0.2, 0.1)
    assert result.passed
    assert np.linalg.norm(full.eta - estimate.eta) <= result.e_eta + 1e-12
    assert np.linalg.norm(geometry.C @ (full.eta - estimate.eta)) <= result.E + 1e-12
    assert result.residual_term > 0
    assert result.nonlinear_term > 0
    np.testing.assert_allclose(result.E, sum(result.terms))
    # The cache contains only Taylor data, scalar envelopes and prior aggregates.
    assert not hasattr(cache, "A") and not hasattr(cache, "factors")


def test_certificate_reports_radius_margin_and_geometry_failures():
    factors = LinearResidualFactors(np.array([[1.0]]), np.array([0.2]), alpha=0.1)
    prior = QuadraticPrior(np.zeros(1), np.eye(1))
    cache = CertifiedFactorCache.from_factors(factors, prior, np.zeros(1))
    estimate = solve_estimate(factors, prior, indices=[])
    valid = geometry_for([[0.1]])
    small = omission_certificate(cache, [], estimate, valid, 1, 0.01, 0.1)
    assert not small.passed and small.reason == "estimator_bound_exceeds_radius"
    outside = omission_certificate(cache, [], estimate, valid, 1, valid.rho_sr, 0.1)
    assert not outside.passed and outside.reason == "outside_strong_regularity_radius"
    large_response = omission_certificate(
        cache, [], estimate, geometry_for([[100.0]]), 1, 0.2, 0.1
    )
    assert not large_response.passed and large_response.reason == "decision_bound_exceeds_margin"
    invalid = SimpleNamespace(valid=False, reason="zero margin")
    rejected = omission_certificate(cache, [], estimate, invalid, 1, 0.2, 0.1)
    assert not rejected.passed and rejected.reason == "invalid_geometry: zero margin"


def test_stationarity_residual_remains_when_all_factors_are_selected():
    factors = LinearResidualFactors(np.eye(2), np.zeros(2))
    prior = QuadraticPrior(np.zeros(2), np.eye(2))
    cache = CertifiedFactorCache.from_factors(factors, prior, np.zeros(2))
    estimate = EstimateResult(np.zeros(2), 0.0, 1e-6, 0, False)
    result = omission_certificate(
        cache, None, estimate, geometry_for(np.eye(2)), 2, 0.1, 0.1
    )
    assert result.passed
    assert result.query_tail == result.orthogonal_tail == 0
    np.testing.assert_allclose(result.e_eta, 1e-6 / cache.mu)
    np.testing.assert_allclose(result.residual_term, 1e-6 / cache.mu)


def test_quartic_cache_does_not_claim_pseudohuber_support():
    factors = LinearResidualFactors(np.eye(2), np.zeros(2), loss="pseudo_huber")
    with pytest.raises(ValueError, match="quartic"):
        CertifiedFactorCache.from_factors(factors, QuadraticPrior(np.zeros(2), np.eye(2)), np.zeros(2))
