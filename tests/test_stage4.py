"""Stage 4: pseudo-Huber cache envelopes and ASV selected-branch KKT derivatives."""

import json
from pathlib import Path

import numpy as np

from dsa.control.asv_kkt import ASVKKT
from dsa.control.asv_mpc import ASVMPC, reference_window
from dsa.estimation import GrowingFactors, HistoryCache, QuadraticPrior
from dsa.models.asv import Route

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "asv.json").read_text())


def test_pseudo_huber_envelopes_and_ball_curvature_bound():
    rng = np.random.default_rng(5)
    store = GrowingFactors(20, 6, 3, loss="pseudo_huber", delta=0.8)
    store.append(rng.normal(size=(12, 6, 3)), 2.0 * rng.normal(size=(12, 6)))
    prior = QuadraticPrior(np.zeros(3), 0.5 * np.eye(3))
    metric = np.array([[3.0, 0.4, 0.0], [0.4, 2.0, 0.1], [0.0, 0.1, 1.5]])
    cache = HistoryCache(store, prior, metric, capacity=20)
    cache.store(np.arange(12), np.array([0.1, -0.2, 0.3]))
    cache.store([2, 7], np.array([0.0, 0.1, -0.1]))
    center, radius = np.array([0.2, 0.0, 0.1]), 0.5
    idx = np.arange(12)
    bounds = cache.gradient_bounds(center, radius, idx)
    curvature = cache.curvature_bound(center, radius, 12)
    mu = cache.mu(12, center, radius)
    reference = cache.whitened_matrix(cache.reference_hessian(12))
    for _ in range(50):
        z = rng.normal(size=3)
        z *= radius * rng.uniform() / np.linalg.norm(z)
        point = center + np.linalg.solve(cache.chol.T, z)
        _, gradients, hessians = store.factor_terms(point)
        err = np.linalg.norm(cache.whiten_dual(gradients - cache.surrogate(point, idx)), axis=1)
        assert np.all(err <= bounds + 1e-10)
        full = cache.whitened_matrix(prior.precision + hessians.sum(axis=0))
        assert np.linalg.norm(full - reference, 2) <= curvature + 1e-10
        assert np.linalg.eigvalsh(full)[0] >= mu - 1e-10


def test_asv_kkt_input_sensitivity_matches_finite_differences():
    mpc, r = ASVMPC(CONFIG), CONFIG["route"]
    kkt = ASVKKT(mpc)
    route = Route(r["segments"], r["start"], r["heading"])
    eta = np.asarray(CONFIG["eta_true"])
    x0 = np.array([4.0, 0.5, 0.6, 0.8, -0.05, 0.12])
    ref, chan, _ = reference_window(route, x0[:2], x0[2], 0.0, r["speed"], mpc.N, 0.2)
    sol = mpc.solve(x0, eta, ref, chan)
    lin = kkt.linearize(sol)
    assert lin.supported
    warm = (sol.z, sol.lam_g, sol.lam_x)
    for j in range(5):
        h = 1e-5 * np.eye(5)[j]
        up = mpc.solve(x0, eta + h, ref, chan, warm=warm).inputs[0]
        down = mpc.solve(x0, eta - h, ref, chan, warm=warm).inputs[0]
        np.testing.assert_allclose(lin.du_deta[:, j], (up - down) / 2e-5, rtol=1e-3, atol=1e-2)
