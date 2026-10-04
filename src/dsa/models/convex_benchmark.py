"""Convex benchmark: mass-spring-damper with unknown damping and stiffness.

x = (position, velocity), x+ = A(eta) x + B u with
    A(eta) = A0 + eta_1 A_damp + eta_2 A_stiff,
so eta_1 shifts the damping and eta_2 the stiffness. The auxiliary record
y_j = g_j^T eta + eps_j is generated in blocks (oldest first): an old block
that is informative about damping, a block informative about stiffness, a long
weakly informative tail, and one weak factor per control step.
"""

from __future__ import annotations

import numpy as np

from dsa.control import LinearMPC
from dsa.estimation import LinearResidualFactors, QuadraticPrior


def system_matrices(model: dict):
    dt = model["dt"]
    k0, c0 = model["stiffness"], model["damping"]
    A0 = np.array([[1.0, dt], [-dt * k0, 1.0 - dt * c0]])
    A_damp = np.array([[0.0, 0.0], [0.0, -dt * model["damping_scale"]]])
    A_stiff = np.array([[0.0, 0.0], [-dt * model["stiffness_scale"], 0.0]])
    B = np.array([[0.5 * dt * dt], [dt]])
    return A0, np.stack((A_damp, A_stiff)), B


def make_controller(config: dict) -> LinearMPC:
    A0, directions, B = system_matrices(config["model"])
    mpc = config["mpc"]
    return LinearMPC(
        A0=A0, A_directions=directions, B=B,
        **{key: np.asarray(mpc[key], dtype=float) for key in
           ("Q", "R", "Q_terminal", "state_lower", "state_upper", "input_lower", "input_upper")},
        horizon=mpc["horizon"], solver_tolerance=mpc["solver_tolerance"],
    )


def generate_record(config: dict, seed: int):
    """Return the full design/target record and block labels (0..3)."""
    rng = np.random.default_rng(seed)
    history = config["history"]
    eta = np.asarray(config["model"]["eta_true"], dtype=float)
    designs, labels = [], []
    for label, block in enumerate(history["blocks"]):
        n = block["count"]
        direction = np.asarray(block["direction"], dtype=float)
        jitter = block.get("jitter", 0.0) * rng.uniform(-1.0, 1.0, size=(n, 2))
        rows = block["gain"] * (direction + jitter)
        if block.get("rotating", False):
            phase = rng.uniform(0, 2 * np.pi) + 0.37 * np.arange(n)
            rows = block["gain"] * np.column_stack((np.cos(phase), np.sin(phase)))
        designs.append(rows)
        labels.append(np.full(n, label))
    online = history["online"]
    n_online = config["steps"]
    phase = rng.uniform(0, 2 * np.pi) + 0.37 * np.arange(n_online)
    designs.append(online["gain"] * np.column_stack((np.cos(phase), np.sin(phase))))
    labels.append(np.full(n_online, len(history["blocks"])))
    design = np.vstack(designs)
    noise = history["noise_bound"] * rng.uniform(-1.0, 1.0, size=design.shape[0])
    return design, design @ eta + noise, np.concatenate(labels)


def estimator_parts(config: dict, design, targets):
    est = config["estimator"]
    factors = LinearResidualFactors(design, targets, loss="quartic", alpha=est["alpha"])
    prior = QuadraticPrior(np.asarray(est["prior_mean"], dtype=float),
                           est["prior_precision"] * np.eye(design.shape[1]))
    return factors, prior
