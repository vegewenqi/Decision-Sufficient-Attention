"""Stage-one parameterized linear plant and auxiliary observations.

The auxiliary record follows the paper's y_j = g_j.T @ eta + noise model.
It is a synthetic identification signal, not a claimed ASV sensor model.
"""

from __future__ import annotations

import numpy as np


def system_matrix(model: dict, eta: np.ndarray) -> np.ndarray:
    return np.asarray(model["A0"], dtype=float) + np.einsum(
        "p,pij->ij", eta, np.asarray(model["A_directions"], dtype=float)
    )


def generate_observations(config: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate a reproducible record; the runner exposes only its causal prefix."""
    rng = np.random.default_rng(seed)
    total = config["initial_history"] + config["steps"]
    eta = np.asarray(config["model"]["eta_true"], dtype=float)
    if eta.shape != (2,):
        raise ValueError("The stage-one generator is defined for two parameters.")
    index = np.arange(total)
    design = np.column_stack((0.35 + 0.05 * np.cos(0.31 * index), 0.08 * np.sin(0.23 * index)))
    # Early excitation identifies both coordinates. Later samples are weaker.
    early = index < config["observations"]["exciting_prefix"]
    design[early & (index % 2 == 0)] = (1.0, 0.2)
    design[early & (index % 2 == 1)] = (0.15, 1.0)
    bound = config["observations"]["noise_bound"]
    targets = design @ eta + rng.uniform(-bound, bound, size=total)
    return design, targets


def reference_at(config: dict, step: int) -> np.ndarray:
    value = np.zeros(len(config["model"]["x0"]), dtype=float)
    for segment in config["reference"]:
        if step >= segment["start_step"]:
            value = np.asarray(segment["state"], dtype=float)
    return value
