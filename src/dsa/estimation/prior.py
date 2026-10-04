"""Positive-definite quadratic arrival prior."""

from __future__ import annotations

import numpy as np

from .factors import _parameter_vector


class QuadraticPrior:
    """The prior ``0.5 * (eta - mean).T @ precision @ (eta - mean)``."""

    def __init__(self, mean, precision):
        mean = np.asarray(mean, dtype=float)
        precision = np.asarray(precision, dtype=float)
        if mean.ndim != 1 or mean.size == 0 or not np.all(np.isfinite(mean)):
            raise ValueError("mean must be a nonempty finite vector")
        if precision.shape != (mean.size, mean.size):
            raise ValueError("precision must be a square matrix matching mean")
        if not np.all(np.isfinite(precision)) or not np.allclose(
            precision, precision.T, rtol=1e-12, atol=1e-14
        ):
            raise ValueError("precision must be finite and symmetric")
        precision = 0.5 * (precision + precision.T)
        try:
            np.linalg.cholesky(precision)
        except np.linalg.LinAlgError as exc:
            raise ValueError("precision must be positive definite") from exc
        self.mean = np.array(mean, copy=True)
        self.precision = np.array(precision, copy=True)
        self.mean.setflags(write=False)
        self.precision.setflags(write=False)

    @property
    def n_parameters(self) -> int:
        return self.mean.size

    def evaluate(self, eta):
        displacement = _parameter_vector(eta, self.n_parameters) - self.mean
        gradient = self.precision @ displacement
        return 0.5 * float(displacement @ gradient), gradient, self.precision
