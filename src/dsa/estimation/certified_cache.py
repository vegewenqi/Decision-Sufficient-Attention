"""Analytic quartic factor envelopes in the information metric M_eta = I.

Only initialization reads raw factors. Later evaluation uses cached Taylor
coefficients and two nonnegative scalar envelope coefficients per factor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .factors import LinearResidualFactors, _parameter_vector
from .prior import QuadraticPrior


@dataclass(frozen=True)
class CertifiedFactorCache:
    """Fixed-anchor affine gradient cache with globally valid quartic bounds.

    The parameter domain is R^p. ``mu`` bounds the full objective curvature
    using the prior plus every factor's quadratic loss term. The reference
    Hessian includes the prior plus every factor Hessian at the anchor.
    Neither omitted nor selected raw factors are accessed after construction.
    """

    anchor: np.ndarray
    gradients: np.ndarray
    hessians: np.ndarray
    reference_hessian: np.ndarray
    mu: float
    mu_hat: float
    gradient_quadratic: np.ndarray
    gradient_cubic: np.ndarray

    def __post_init__(self):
        for name in (
            "anchor", "gradients", "hessians", "reference_hessian",
            "gradient_quadratic", "gradient_cubic",
        ):
            array = np.array(getattr(self, name), dtype=float, copy=True)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if self.anchor.ndim != 1 or self.anchor.size == 0:
            raise ValueError("anchor must be a nonempty parameter vector")
        p = self.anchor.size
        if self.gradients.ndim != 2 or self.gradients.shape[1] != p:
            raise ValueError("gradients must have shape (L, p)")
        L = self.gradients.shape[0]
        if self.hessians.shape != (L, p, p) or self.reference_hessian.shape != (p, p):
            raise ValueError("cached Hessian dimensions must match gradients")
        if self.gradient_quadratic.shape != (L,) or self.gradient_cubic.shape != (L,):
            raise ValueError("envelope coefficients must have one entry per factor")
        if np.any(self.gradient_quadratic < 0) or np.any(self.gradient_cubic < 0):
            raise ValueError("envelope coefficients must be nonnegative")
        if not np.isfinite(self.mu) or not np.isfinite(self.mu_hat):
            raise ValueError("curvature lower bounds must be finite")
        if self.mu <= 0 or self.mu_hat <= 0:
            raise ValueError("curvature lower bounds must be positive")

    @classmethod
    def from_factors(cls, factors: LinearResidualFactors, prior: QuadraticPrior, anchor):
        """Preprocess all factors once; account for this work separately."""
        if factors.loss != "quartic":
            raise ValueError("this certified cache currently supports only quartic loss")
        if factors.n_parameters != prior.n_parameters:
            raise ValueError("factors and prior must have the same parameter dimension")
        anchor = _parameter_vector(anchor, factors.n_parameters)
        _, gradients, hessians = factors.factor_terms(anchor)
        residuals = np.einsum("lmp,p->lm", factors.A, anchor) - factors.b
        row_norms = np.linalg.norm(factors.A, axis=2)
        weighted_cubic = factors.weights * row_norms ** 3
        gradient_quadratic = 3.0 * factors.alpha * np.sum(
            weighted_cubic * np.abs(residuals), axis=1
        )
        gradient_cubic = factors.alpha * np.sum(
            weighted_cubic * row_norms, axis=1
        )
        quadratic_hessian = prior.precision + np.einsum(
            "lm,lmp,lmq->pq", factors.weights, factors.A, factors.A
        )
        reference_hessian = prior.precision + np.sum(hessians, axis=0)
        return cls(
            anchor=anchor,
            gradients=gradients,
            hessians=hessians,
            reference_hessian=reference_hessian,
            mu=float(np.linalg.eigvalsh(quadratic_hessian)[0]),
            mu_hat=float(np.linalg.eigvalsh(reference_hessian)[0]),
            gradient_quadratic=gradient_quadratic,
            gradient_cubic=gradient_cubic,
        )

    @property
    def n_factors(self) -> int:
        return self.gradients.shape[0]

    @property
    def n_parameters(self) -> int:
        return self.anchor.size

    def surrogate(self, eta):
        """Affine cached factor gradients at any posterior point, shape (L,p)."""
        displacement = _parameter_vector(eta, self.n_parameters) - self.anchor
        return self.gradients + np.einsum("lpq,q->lp", self.hessians, displacement)

    def _anchor_distance(self, center, radius):
        center = _parameter_vector(center, self.n_parameters)
        radius = float(radius)
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("radius must be finite and nonnegative")
        return float(np.linalg.norm(center - self.anchor)) + radius

    def gradient_bounds(self, center, radius):
        """Per-factor gradient error bounds uniformly on the requested ball."""
        distance = self._anchor_distance(center, radius)
        return self.gradient_quadratic * distance ** 2 + self.gradient_cubic * distance ** 3

    def curvature_bound(self, center, radius) -> float:
        """Full Hessian/reference spectral error bound, including ALL factors."""
        distance = self._anchor_distance(center, radius)
        return float(np.sum(
            2.0 * self.gradient_quadratic * distance
            + 3.0 * self.gradient_cubic * distance ** 2
        ))
