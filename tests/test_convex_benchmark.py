"""Convex benchmark: metric cache envelopes, KKT perturbation bounds, short benchmark audit."""

import json
from pathlib import Path

import numpy as np

from dsa.attention.geometry import continuation_signature, decision_geometry
from dsa.estimation import HistoryCache, LinearResidualFactors, QuadraticPrior, solve_estimate
from dsa.evaluation.convex_benchmark import run_episode
from dsa.models.convex_benchmark import make_controller

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "convex_benchmark.json").read_text())


def test_metric_envelopes_cover_gradients_and_curvature():
    rng = np.random.default_rng(3)
    factors = LinearResidualFactors(rng.normal(size=(8, 2, 2)), rng.normal(size=(8, 2)), alpha=0.3)
    prior = QuadraticPrior(np.zeros(2), np.eye(2))
    metric = np.array([[4.0, 0.5], [0.5, 2.0]])
    cache = HistoryCache(factors, prior, metric)
    cache.store(np.arange(8), np.array([0.2, -0.1]))
    cache.store([0, 3], np.array([-0.3, 0.4]))  # mixed per-factor anchors
    center, radius = np.array([0.1, 0.2]), 0.4
    bounds = cache.gradient_bounds(center, radius, np.arange(8))
    curvature = cache.curvature_bound(center, radius, 8)
    reference = cache.whitened_matrix(cache.reference_hessian(8))
    for _ in range(40):
        z = rng.normal(size=2)
        z *= radius * rng.uniform() / np.linalg.norm(z)
        point = center + np.linalg.solve(cache.chol.T, z)  # ||point-center||_M <= radius
        _, gradients, hessians = factors.factor_terms(point)
        errors = np.linalg.norm(cache.whiten_dual(gradients - cache.surrogate(point, np.arange(8))), axis=1)
        assert np.all(errors <= bounds + 1e-12)
        full = cache.whitened_matrix(prior.precision + hessians.sum(axis=0))
        assert np.linalg.norm(full - reference, 2) <= curvature + 1e-12
        assert np.linalg.eigvalsh(full)[0] >= cache.mu(8) - 1e-12


def test_decision_operator_and_lipschitz_bound_dominate_continuation():
    mpc = make_controller(CONFIG)
    chol = np.linalg.cholesky(np.diag([50.0, 15.0]))
    eta = np.array([0.75, -0.3])
    for state in ([2.0, 0.0], [1.4, -0.75], [0.3, 0.2]):
        solution = mpc.solve(state, eta)
        geometry = decision_geometry(mpc, solution, chol, 0.02)
        assert geometry.valid
        whiten_t = np.linalg.inv(chol).T

        def C_at(z, h=1e-6):
            cols = []
            for q in range(2):
                dz = np.zeros(2)
                dz[q] = h
                plus, _ = continuation_signature(mpc, solution, geometry, eta + whiten_t @ (z + dz))
                minus, _ = continuation_signature(mpc, solution, geometry, eta + whiten_t @ (z - dz))
                cols.append((plus - minus) / (2 * h))
            return geometry.weights[:, None] * np.array(cols).T

        np.testing.assert_allclose(C_at(np.zeros(2)), geometry.C, atol=1e-5)
        radius = 0.5
        bound = geometry.lipschitz_bound(radius)
        assert np.isfinite(bound) and radius < geometry.rho_sr
        for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            z = radius * np.array([np.cos(angle), np.sin(angle)])
            assert np.linalg.norm(C_at(z) - C_at(np.zeros(2)), 2) <= bound * radius + 1e-6


def test_short_benchmark_episode_certifies_and_passes_audit():
    config = dict(CONFIG, steps=6)
    episode = run_episode(config, 101, config["contexts"][1])
    for row in episode["steps"]:
        assert row["k"] < row["count"]
        if row["certified"]:
            assert not row["discrepancy"], row["checks"]
            assert row["err_Proposed"] < 1.0 - config["attention"]["beta"]
