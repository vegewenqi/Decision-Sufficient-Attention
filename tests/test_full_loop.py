"""One integration check for the causal simulation and saved numerical record."""
import json
from pathlib import Path

import numpy as np

from dsa.evaluation.full_loop import run_full_loop
from dsa.estimation import LinearResidualFactors, QuadraticPrior, solve_estimate
from dsa.models.convex import system_matrix


def test_full_loop_record_is_causal_and_matches_plant(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "tests" / "data" / "convex_smoke.json").read_text())
    config["steps"] = 8
    output = tmp_path / "full"
    summary = run_full_loop(config, output, root, plot=False)
    assert summary["passed"]
    assert summary["mpc_solved_steps"] == 8
    assert summary["kkt_supported_steps"] == 8
    assert json.loads((output / "manifest.json").read_text())["status"] == "completed"
    data = np.load(output / "trajectory.npz")
    A = system_matrix(config["model"], data["eta_true"])
    B = np.asarray(config["model"]["B"])
    np.testing.assert_allclose(data["states"][1:], data["states"][:-1] @ A.T + data["inputs"] @ B.T, atol=1e-12)
    # An independent estimate using only the first available prefix reproduces
    # the first controller estimate, even though a longer record was generated.
    count = config["initial_history"] + 1
    estimator = config["estimator"]
    factors = LinearResidualFactors(data["observation_design"][:count], data["observations"][:count],
                                    loss=estimator["loss"], alpha=estimator["alpha"], delta=estimator["delta"])
    prior = QuadraticPrior(estimator["prior_mean"], estimator["prior_precision"])
    independent = solve_estimate(factors, prior, tolerance=estimator["tolerance"])
    assert independent.converged
    np.testing.assert_allclose(data["estimates"][0], independent.eta, atol=1e-9)
    assert summary["history_end"] == count + config["steps"] - 1
