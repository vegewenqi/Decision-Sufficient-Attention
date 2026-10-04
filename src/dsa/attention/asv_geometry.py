"""ASV decision geometry: normalized operator from the selected-branch KKT and
sample-validated derivative envelopes.

For the nonconvex ASV MPC the Lipschitz constant L_C and the strong-regularity
radius come from envelopes precomputed on development rollouts (scripts/
calibrate_asv_envelopes.py): for every signature row r (identified by its
constraint key), L_r bounds ||D_eta Psi_r(eta_1) - D_eta Psi_r(eta_2)|| per unit
whitened distance within the validated radius rho_val. With the current
normalization weights w_r (1/delta_u or 1/m_r),

    ||C(eta_1) - C(eta_2)||_2 <= sqrt(sum_r (w_r L_r)^2) ||eta_1 - eta_2||_M.

These envelopes are sample-validated (with an inflation factor), not interval
proofs; the paper reports them as such.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg


def envelope_group(key):
    """Stage-free group label used when an exact key was not sampled."""
    return (key[0], key[1]) + tuple(key[3:])


@dataclass
class Envelopes:
    exact: dict
    group: dict
    rho_validated: float
    inflation: float

    @classmethod
    def from_json(cls, data: dict) -> "Envelopes":
        exact = {tuple(json_key): value for json_key, value in data["exact"]}
        group = {tuple(json_key): value for json_key, value in data["group"]}
        return cls(exact, group, data["rho_validated"], data["inflation"])

    def lookup(self, key) -> float:
        if key in self.exact:
            return self.inflation * self.exact[key]
        group = envelope_group(key)
        if group in self.group:
            return self.inflation * self.group[group]
        return np.inf


@dataclass
class ASVGeometry:
    valid: bool
    reason: str
    C: np.ndarray | None = None
    singular_values: np.ndarray | None = None
    Vt: np.ndarray | None = None
    rho_sr: float = 0.0
    n_inputs: int = 2
    margins: np.ndarray | None = None
    signature: np.ndarray | None = None
    weights: np.ndarray | None = None
    active_keys: tuple = ()
    row_keys: tuple = ()
    lipschitz: float = np.inf
    linearization: object = None

    def lipschitz_bound(self, radius: float) -> float:
        return self.lipschitz if radius <= self.rho_sr else np.inf


def asv_geometry(linearization, metric_chol, delta_u, envelopes: Envelopes | None) -> ASVGeometry:
    if not linearization.supported:
        return ASVGeometry(False, linearization.reason, linearization=linearization)
    gamma = linearization.signature[2:]
    if np.any(gamma <= 0):
        return ASVGeometry(False, "nonpositive margin", linearization=linearization)
    weights = np.concatenate((np.full(2, 1.0 / delta_u), 1.0 / gamma))
    whiten_t = linalg.solve_triangular(metric_chol, np.eye(metric_chol.shape[0]), lower=True).T
    C = weights[:, None] * linearization.dpsi_deta @ whiten_t
    _, singular, Vt = np.linalg.svd(C, full_matrices=False)
    if envelopes is None:
        lipschitz, rho = np.inf, 0.0
    else:
        L_rows = np.array([envelopes.lookup(key) for key in linearization.row_keys])
        lipschitz = float(np.sqrt(np.sum((weights * L_rows) ** 2)))
        rho = envelopes.rho_validated
    return ASVGeometry(True, "valid", C=C, singular_values=singular, Vt=Vt, rho_sr=rho,
                       margins=gamma, signature=linearization.signature, weights=weights,
                       active_keys=linearization.active_keys, row_keys=linearization.row_keys,
                       lipschitz=lipschitz, linearization=linearization)
