"""Anchored Taylor caches; these do not provide an omission certificate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .factors import LinearResidualFactors, _parameter_vector


@dataclass(frozen=True)
class FactorGradientCache:
    """Store each factor's gradient and Hessian at one common anchor.

    ``surrogate`` returns the affine cached gradient from the paper. No
    validity region, remainder envelope, or decision certificate is inferred.
    """

    anchor: np.ndarray
    gradients: np.ndarray
    hessians: np.ndarray

    def __post_init__(self):
        anchor = np.array(self.anchor, dtype=float, copy=True)
        gradients = np.array(self.gradients, dtype=float, copy=True)
        hessians = np.array(self.hessians, dtype=float, copy=True)
        if anchor.ndim != 1 or anchor.size == 0:
            raise ValueError("anchor must be a nonempty parameter vector")
        if gradients.ndim != 2 or gradients.shape[1] != anchor.size:
            raise ValueError("gradients must have shape (L, p)")
        if hessians.shape != (gradients.shape[0], anchor.size, anchor.size):
            raise ValueError("hessians must have shape (L, p, p)")
        for name, array in (
            ("anchor", anchor), ("gradients", gradients), ("hessians", hessians)
        ):
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must contain only finite values")
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @classmethod
    def from_factors(cls, factors: LinearResidualFactors, anchor):
        anchor = _parameter_vector(anchor, factors.n_parameters)
        _, gradients, hessians = factors.factor_terms(anchor)
        return cls(anchor, gradients, hessians)

    def surrogate(self, eta):
        """Return per-factor cached gradients, with shape ``(L, p)``."""
        displacement = _parameter_vector(eta, self.anchor.size) - self.anchor
        return self.gradients + np.einsum("lpq,q->lp", self.hessians, displacement)
