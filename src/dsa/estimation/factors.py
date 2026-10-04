"""Historical affine-residual factors with their original physical weights."""

from __future__ import annotations

import numpy as np


def _parameter_vector(eta, n_parameters: int) -> np.ndarray:
    eta = np.asarray(eta, dtype=float)
    if eta.shape != (n_parameters,) or not np.all(np.isfinite(eta)):
        raise ValueError(f"eta must be a finite vector of shape ({n_parameters},)")
    return eta


class LinearResidualFactors:
    """Sum weighted losses of residuals ``A[j] @ eta - b[j]``.

    ``A`` has shape ``(L, m, p)`` or ``(L, p)`` for scalar factors.
    Weights can be scalar, one per factor, or one per residual. Selecting a
    support only selects factors; it never renormalizes their weights.
    """

    def __init__(
        self, A, b, weights=None, loss="quartic", alpha=0.25, delta=0.5
    ):
        A = np.asarray(A, dtype=float)
        b = np.asarray(b, dtype=float)
        if A.ndim == 2:
            A = A[:, None, :]
            if b.ndim == 1:
                b = b[:, None]
        if A.ndim != 3 or A.shape[1] == 0 or A.shape[2] == 0:
            raise ValueError("A must have shape (L, m, p) or (L, p), with m,p > 0")
        if b.shape != A.shape[:2]:
            raise ValueError("b must match the factor and residual dimensions of A")
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
            raise ValueError("A and b must contain only finite values")
        if weights is None:
            weights = np.ones(A.shape[:2], dtype=float)
        else:
            weights = np.asarray(weights, dtype=float)
            if weights.shape == (A.shape[0],):
                weights = weights[:, None]
            try:
                weights = np.broadcast_to(weights, A.shape[:2])
            except ValueError as exc:
                raise ValueError("weights must be scalar, per-factor, or per-residual") from exc
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("weights must be finite and nonnegative")

        loss = str(loss).lower().replace("-", "_")
        if loss == "pseudohuber":
            loss = "pseudo_huber"
        if loss not in {"quartic", "pseudo_huber"}:
            raise ValueError("loss must be 'quartic' or 'pseudo_huber'")
        alpha, delta = float(alpha), float(delta)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError("delta must be positive and finite")
        self.A = np.array(A, copy=True)
        self.b = np.array(b, copy=True)
        self.weights = np.array(weights, copy=True)
        for array in (self.A, self.b, self.weights):
            array.setflags(write=False)
        self.loss, self.alpha, self.delta = loss, alpha, delta

    @property
    def n_factors(self) -> int:
        return self.A.shape[0]

    @property
    def n_parameters(self) -> int:
        return self.A.shape[2]

    def _indices(self, indices):
        if indices is None:
            return slice(None)
        indices = np.asarray(indices)
        if indices.ndim != 1:
            raise ValueError("indices must be a one-dimensional support or boolean mask")
        if indices.dtype == np.bool_:
            if indices.shape != (self.n_factors,):
                raise ValueError("boolean support must have one entry per factor")
            return np.flatnonzero(indices)
        if indices.size == 0:
            return np.empty(0, dtype=np.intp)
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("support indices must be integers")
        if np.any(indices < 0) or np.any(indices >= self.n_factors):
            raise ValueError("support index is outside the factor store")
        if np.unique(indices).size != indices.size:
            raise ValueError("a support cannot contain duplicate factor indices")
        return indices.astype(np.intp, copy=False)

    def _residual_terms(self, residual: np.ndarray):
        if self.loss == "quartic":
            squared = residual * residual
            value = 0.5 * squared + (self.alpha / 4.0) * squared * squared
            first = residual * (1.0 + self.alpha * squared)
            second = 1.0 + 3.0 * self.alpha * squared
        else:
            scale = np.hypot(self.delta, residual)
            # Rationalization avoids cancellation near residual = 0.
            value = self.delta * (residual / (scale + self.delta)) * residual
            first = self.delta * (residual / scale)
            second = (self.delta / scale) ** 3
        return value, first, second

    def factor_terms(self, eta, indices=None):
        """Return values ``(k,)``, gradients ``(k,p)``, Hessians ``(k,p,p)``."""
        eta = _parameter_vector(eta, self.n_parameters)
        support = self._indices(indices)
        A, b, weights = self.A[support], self.b[support], self.weights[support]
        residual = np.einsum("lmp,p->lm", A, eta) - b
        value, first, second = self._residual_terms(residual)
        values = np.sum(weights * value, axis=1)
        gradients = np.einsum("lm,lmp->lp", weights * first, A)
        hessians = np.einsum("lm,lmp,lmq->lpq", weights * second, A, A)
        return values, gradients, hessians

    def evaluate(self, eta, indices=None):
        """Return the selected factors' total value, gradient, and Hessian."""
        values, gradients, hessians = self.factor_terms(eta, indices=indices)
        return float(np.sum(values)), np.sum(gradients, axis=0), np.sum(hessians, axis=0)


class GrowingFactors(LinearResidualFactors):
    """Preallocated factor store that receives one block per sampling instant.

    ``n_factors`` is the number of blocks received so far. Arrays are views of
    the first ``n_factors`` rows of the preallocated storage.
    """

    def __init__(self, capacity, n_rows, n_parameters, loss="pseudo_huber", alpha=0.25, delta=0.5):
        self._A = np.zeros((capacity, n_rows, n_parameters))
        self._b = np.zeros((capacity, n_rows))
        self._w = np.zeros((capacity, n_rows))
        self._count = 0
        super().__init__(np.zeros((1, n_rows, n_parameters)), np.zeros((1, n_rows)),
                         loss=loss, alpha=alpha, delta=delta)

    def append(self, A, b, weights=None):
        A = np.asarray(A, dtype=float)
        if A.ndim == 2:
            A, b = A[None], np.asarray(b, dtype=float)[None]
            weights = None if weights is None else np.asarray(weights, dtype=float)[None]
        n = A.shape[0]
        if self._count + n > self._A.shape[0]:
            raise ValueError("factor store capacity exceeded")
        sl = slice(self._count, self._count + n)
        self._A[sl], self._b[sl] = A, b
        self._w[sl] = 1.0 if weights is None else weights
        self._count += n

    @property
    def A(self):
        return self._A[: self._count]

    @A.setter
    def A(self, value):
        pass

    @property
    def b(self):
        return self._b[: self._count]

    @b.setter
    def b(self, value):
        pass

    @property
    def weights(self):
        return self._w[: self._count]

    @weights.setter
    def weights(self, value):
        pass

    @property
    def n_factors(self) -> int:
        return self._count
