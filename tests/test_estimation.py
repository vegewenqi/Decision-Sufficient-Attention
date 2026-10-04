"""Numerical checks for the common estimator and its original factor weights."""

import numpy as np
import pytest

from dsa.estimation import (
    FactorGradientCache,
    LinearResidualFactors,
    QuadraticPrior,
    solve_estimate,
)


@pytest.mark.parametrize("loss", ["quartic", "pseudo_huber"])
def test_factor_derivatives_against_central_differences(loss):
    rng = np.random.default_rng(123)
    factors = LinearResidualFactors(
        rng.normal(size=(7, 3, 2)),
        rng.normal(size=(7, 3)),
        weights=rng.uniform(0.1, 2.0, size=(7, 3)),
        loss=loss,
    )
    eta = np.array([0.3, -0.2])
    _, gradient, hessian = factors.evaluate(eta)
    step = 1e-5
    numeric_gradient = np.zeros(2)
    numeric_hessian = np.zeros((2, 2))
    for column in range(2):
        offset = step * np.eye(2)[column]
        plus = factors.evaluate(eta + offset)
        minus = factors.evaluate(eta - offset)
        numeric_gradient[column] = (plus[0] - minus[0]) / (2.0 * step)
        numeric_hessian[:, column] = (plus[1] - minus[1]) / (2.0 * step)
    np.testing.assert_allclose(gradient, numeric_gradient, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(hessian, numeric_hessian, rtol=2e-8, atol=2e-8)


@pytest.mark.parametrize("loss", ["quartic", "pseudo_huber"])
def test_selected_support_preserves_original_factor_weights(loss):
    A = np.array([[1.0, 2.0], [-2.0, 0.5], [0.2, 1.0]])
    b = np.array([1.0, -0.5, 2.0])
    weights = np.array([0.3, 7.0, 2.0])
    factors = LinearResidualFactors(A, b, weights=weights, loss=loss)
    eta, support = np.array([0.4, -0.1]), np.array([0, 2])
    selected = factors.evaluate(eta, indices=support)
    explicit = LinearResidualFactors(
        A[support], b[support], weights=weights[support], loss=loss
    ).evaluate(eta)
    for actual, expected in zip(selected, explicit):
        np.testing.assert_allclose(actual, expected)
    values, gradients, hessians = factors.factor_terms(eta)
    assert values.shape == (3,)
    assert gradients.shape == (3, 2)
    assert hessians.shape == (3, 2, 2)
    with pytest.raises(ValueError, match="duplicate"):
        factors.evaluate(eta, indices=[0, 0])


@pytest.mark.parametrize("loss", ["quartic", "pseudo_huber"])
@pytest.mark.parametrize("initial_offset", [[2.8, -1.6], [1e-9, -2e-9]])
def test_newton_converges_to_known_stationary_point(loss, initial_offset):
    factors = LinearResidualFactors(
        np.array([[1.0, 0.3], [-0.4, 2.0], [1.3, -0.7]]),
        np.array([0.1, -0.6, 0.5]),
        weights=np.array([0.4, 2.0, 1.0]),
        loss=loss,
    )
    target = np.array([0.2, -0.4])
    precision = np.array([[2.0, 0.3], [0.3, 1.5]])
    # Construct the prior so the strictly convex objective has this known root.
    _, target_gradient, _ = factors.evaluate(target)
    prior = QuadraticPrior(target + np.linalg.solve(precision, target_gradient), precision)
    result = solve_estimate(factors, prior, initial=target + np.array(initial_offset))
    assert result.converged
    assert result.gradient_norm <= 1e-9
    assert 0 < result.iterations <= 60
    np.testing.assert_allclose(result.eta, target, rtol=0, atol=1e-9)


def test_empty_support_returns_prior_minimizer_and_limit_is_reported():
    factors = LinearResidualFactors(np.eye(2), np.ones(2))
    prior = QuadraticPrior(np.array([0.3, -0.7]), np.diag([2.0, 3.0]))
    result = solve_estimate(factors, prior, initial=np.zeros(2), indices=[])
    assert result.converged
    np.testing.assert_allclose(result.eta, prior.mean, atol=1e-14)
    result = solve_estimate(factors, prior, initial=np.zeros(2), max_iterations=0)
    assert not result.converged
    assert result.iterations == 0


def test_prior_requires_positive_definite_precision():
    with pytest.raises(ValueError, match="positive definite"):
        QuadraticPrior(np.zeros(2), np.diag([1.0, 0.0]))


@pytest.mark.parametrize("loss", ["quartic", "pseudo_huber"])
def test_cache_gradient_matches_anchor_and_has_second_order_error(loss):
    factors = LinearResidualFactors(
        np.array([[1.0, 0.3], [-0.4, 2.0]]),
        np.array([0.1, -0.6]),
        loss=loss,
    )
    anchor = np.array([0.2, -0.4])
    cache = FactorGradientCache.from_factors(factors, anchor)
    np.testing.assert_allclose(cache.surrogate(anchor), factors.factor_terms(anchor)[1])
    direction = np.array([0.5, -0.3])
    errors = []
    for step in [1e-3, 5e-4]:
        eta = anchor + step * direction
        errors.append(np.linalg.norm(cache.surrogate(eta) - factors.factor_terms(eta)[1]))
    assert 3.8 < errors[0] / errors[1] < 4.2
    anchor[:] = 20.0
    np.testing.assert_allclose(cache.anchor, np.array([0.2, -0.4]))
