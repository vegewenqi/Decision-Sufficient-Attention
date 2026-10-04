"""Stage 3: ASV model consistency checks."""

import json
from pathlib import Path

import casadi as ca
import numpy as np

from dsa.control.asv_mpc import ASVMPC, casadi_step, reference_window
from dsa.models.asv import ASVParameters, Route, regression_block, step

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "asv.json").read_text())
PAR = ASVParameters.from_config(CONFIG["vessel"])


def test_regression_block_is_exact_affine_residual_of_the_plant():
    rng = np.random.default_rng(0)
    eta = np.asarray(CONFIG["eta_true"])
    for _ in range(5):
        x = np.r_[rng.normal(size=3), 0.5 + rng.uniform(size=1), 0.2 * rng.normal(size=2)]
        f = rng.uniform(-10, 50, size=2)
        A, a = regression_block(x, f, step(x, f, eta, PAR), PAR, np.ones(5))
        np.testing.assert_allclose(A @ eta - a, 0.0, atol=1e-12)
        other = eta + 0.1
        assert np.linalg.norm(A @ other - a) > 1e-4


def test_casadi_dynamics_match_numpy_plant():
    x, f, eta = ca.SX.sym("x", 6), ca.SX.sym("f", 2), ca.SX.sym("e", 5)
    fun = ca.Function("s", [x, f, eta], [casadi_step(x, f, eta, PAR)])
    xv, fv, ev = np.array([1, 2, 0.3, 1.1, -0.1, 0.05]), np.array([30.0, 12.0]), np.asarray(CONFIG["eta_true"])
    np.testing.assert_allclose(np.asarray(fun(xv, fv, ev)).ravel(), step(xv, fv, ev, PAR), atol=1e-12)


def test_mpc_solves_on_route_and_respects_bounds():
    mpc = ASVMPC(CONFIG)
    r = CONFIG["route"]
    route = Route(r["segments"], r["start"], r["heading"])
    x0 = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])
    ref, chan, _ = reference_window(route, x0[:2], x0[2], 0.0, r["speed"], mpc.N, PAR.dt)
    sol = mpc.solve(x0, np.asarray(CONFIG["eta_true"]), ref, chan)
    assert sol.success
    assert np.all(sol.inputs <= CONFIG["mpc"]["thrust_max"] + 1e-6)
    assert np.all(np.abs(sol.states[1:, 5]) <= CONFIG["mpc"]["yaw_rate_max"] + 1e-6)
