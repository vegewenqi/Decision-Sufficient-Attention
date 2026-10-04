"""Damped Newton estimation on an unconstrained parameter space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .factors import LinearResidualFactors, _parameter_vector
from .prior import QuadraticPrior


@dataclass(frozen=True)
class EstimateResult:
    eta: np.ndarray
    value: float
    gradient_norm: float
    iterations: int
    converged: bool
    gradient: np.ndarray | None = None


def solve_estimate(
    factors: LinearResidualFactors,
    prior: QuadraticPrior,
    initial=None,
    indices=None,
    tolerance=1e-9,
    max_iterations=60,
) -> EstimateResult:
    """Minimize prior plus the original selected factors using damped Newton.

    ``gradient_norm`` is the Euclidean norm of the full objective gradient;
    convergence requires this absolute norm to be at most ``tolerance``.
    Iterations count accepted Newton steps. No parameter bounds are imposed.
    """
    if factors.n_parameters != prior.n_parameters:
        raise ValueError("factors and prior must have the same parameter dimension")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if (
        not isinstance(max_iterations, (int, np.integer))
        or isinstance(max_iterations, (bool, np.bool_))
        or max_iterations < 0
    ):
        raise ValueError("max_iterations must be a nonnegative integer")
    eta = np.array(
        _parameter_vector(prior.mean if initial is None else initial, factors.n_parameters),
        copy=True,
    )
    # Validate once, including when the initial point is already optimal.
    factors._indices(indices)

    def objective(point):
        value, gradient, hessian = factors.evaluate(point, indices=indices)
        prior_value, prior_gradient, prior_hessian = prior.evaluate(point)
        return value + prior_value, gradient + prior_gradient, hessian + prior_hessian

    value, gradient, hessian = objective(eta)
    for iteration in range(max_iterations + 1):
        gradient_norm = float(np.linalg.norm(gradient))
        if not (
            np.isfinite(value)
            and np.isfinite(gradient_norm)
            and np.all(np.isfinite(hessian))
        ):
            raise FloatingPointError("estimator objective or derivatives are not finite")
        if gradient_norm <= tolerance or iteration == max_iterations:
            return EstimateResult(
                eta, float(value), gradient_norm, iteration, gradient_norm <= tolerance,
                gradient.copy(),
            )

        direction = -np.linalg.solve(hessian, gradient)
        slope = float(gradient @ direction)
        step = 1.0
        accepted = False
        for _ in range(60):
            trial_eta = eta + step * direction
            trial_value, trial_gradient, trial_hessian = objective(trial_eta)
            finite_trial = np.isfinite(trial_value) and np.all(np.isfinite(trial_gradient))
            armijo = trial_value <= value + 1e-4 * step * slope
            # Near the minimizer, objective changes may round to zero before
            # the absolute gradient tolerance is reached.
            roundoff = 8.0 * np.finfo(float).eps * max(1.0, abs(value))
            rounding_limited = (
                abs(trial_value - value) <= roundoff
                and np.linalg.norm(trial_gradient) < gradient_norm
            )
            if finite_trial and (armijo or rounding_limited):
                eta, value = trial_eta, trial_value
                gradient, hessian = trial_gradient, trial_hessian
                accepted = True
                break
            step *= 0.5
        if not accepted:
            return EstimateResult(eta, float(value), gradient_norm, iteration, False, gradient.copy())

    raise RuntimeError("unreachable estimator termination")
