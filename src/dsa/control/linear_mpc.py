"""Uncondensed linear MPC with an affine dynamics parameter.

This module provides pointwise QP solutions and fixed-active-set derivatives.
It does not certify a neighborhood, safety, or the validity of a fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import osqp
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, sparse

FloatArray = NDArray[np.float64]


class MPCSolveError(RuntimeError):
    """OSQP did not return a solved QP; no controller action is supplied."""

    def __init__(self, status: str, primal_residual: float, dual_residual: float):
        self.status = status
        self.primal_residual = primal_residual
        self.dual_residual = dual_residual
        super().__init__(
            f"MPC solve failed: {status} "
            f"(primal residual={primal_residual:.3g}, "
            f"dual residual={dual_residual:.3g})"
        )


@dataclass(frozen=True)
class BoundConstraint:
    """One finite bound, written as g(z) <= 0.

    An upper bound has gradient +e_i; a lower bound has gradient -e_i.
    State stages are 1..N and input stages are 0..N-1.
    """

    kind: str
    stage: int
    component: int
    side: str
    qp_row: int
    variable_index: int
    bound: float

    @property
    def sign(self) -> float:
        return 1.0 if self.side == "upper" else -1.0


@dataclass
class MPCSolution:
    states: FloatArray
    inputs: FloatArray
    objective: float
    status: str
    primal_residual: float
    dual_residual: float
    eta: FloatArray
    initial_state: FloatArray
    reference: FloatArray
    primal: FloatArray = field(repr=False)
    constraint_dual: FloatArray = field(repr=False)
    iterations: int = 0
    solve_time: float = 0.0
    _owner_id: int = field(default=0, repr=False)


@dataclass
class KKTSystem:
    """An explicit KKT matrix and its reusable dense LU factorization."""

    matrix: FloatArray = field(repr=False)
    lu: tuple[FloatArray, NDArray[np.int32]] = field(repr=False)
    condition_number: float

    def solve(self, rhs: ArrayLike) -> FloatArray:
        """Solve for one or several right-hand sides without refactorization."""
        values = np.asarray(rhs, dtype=float)
        if values.ndim not in (1, 2) or values.shape[0] != self.matrix.shape[0]:
            raise ValueError("KKT right-hand side has the wrong leading dimension")
        if not np.all(np.isfinite(values)):
            raise ValueError("KKT right-hand side must be finite")
        return linalg.lu_solve(self.lu, values, check_finite=False)


@dataclass
class MPCSensitivity:
    supported: bool
    reason: str | None
    du_deta: FloatArray | None = None
    dstates_deta: FloatArray | None = None
    dinputs_deta: FloatArray | None = None
    active_set: tuple[BoundConstraint, ...] = ()
    inactive_set: tuple[BoundConstraint, ...] = ()
    inactive_slacks: FloatArray = field(default_factory=lambda: np.empty(0))
    active_multipliers: FloatArray = field(default_factory=lambda: np.empty(0))
    min_inactive_slack: float = float("inf")
    min_active_multiplier: float = float("inf")
    dslack_deta: FloatArray | None = None
    dmultiplier_deta: FloatArray | None = None
    kkt_condition: float = float("inf")
    kkt_rank: int = 0
    licq_smallest_singular_value: float = 0.0
    stationarity_residual: float = float("inf")
    linear_system_residual: float = float("inf")
    kkt: KKTSystem | None = field(default=None, repr=False)
    rhs_eta: FloatArray | None = field(default=None, repr=False)
    domega_deta: FloatArray | None = field(default=None, repr=False)


class LinearMPC:
    """Solve x[k+1] = A(eta) x[k] + B u[k] with box constraints.

    The objective is sum((x-reference)'Q(x-reference) + u'R u),
    including a Q_terminal state cost at N. State bounds apply to x[1:N+1]
    only. All dynamics entries are reserved in the OSQP CSC template, so an
    entry initially equal to zero can become nonzero on a later update.
    """

    def __init__(
        self,
        A0: ArrayLike,
        A_directions: ArrayLike,
        B: ArrayLike,
        Q: ArrayLike,
        R: ArrayLike,
        Q_terminal: ArrayLike,
        horizon: int,
        state_lower: ArrayLike | None,
        state_upper: ArrayLike | None,
        input_lower: ArrayLike | None,
        input_upper: ArrayLike | None,
        solver_tolerance: float = 1e-7,
    ):
        self.A0 = np.array(A0, dtype=float, copy=True)
        self.B = np.array(B, dtype=float, copy=True)
        self.A_directions = np.array(A_directions, dtype=float, copy=True)
        if self.A0.ndim != 2 or self.A0.shape[0] != self.A0.shape[1]:
            raise ValueError("A0 must be a square matrix")
        self.nx = self.A0.shape[0]
        if self.nx == 0 or self.B.ndim != 2 or self.B.shape[0] != self.nx:
            raise ValueError("B must have shape (nx, nu), with nx and nu positive")
        self.nu = self.B.shape[1]
        if self.nu == 0:
            raise ValueError("B must have at least one input column")
        if (
            self.A_directions.ndim != 3
            or self.A_directions.shape[1:] != self.A0.shape
            or self.A_directions.shape[0] == 0
        ):
            raise ValueError("A_directions must have shape (p, nx, nx), with p > 0")
        self.neta = self.A_directions.shape[0]
        if not all(np.all(np.isfinite(a)) for a in (self.A0, self.B, self.A_directions)):
            raise ValueError("Dynamics matrices must be finite")
        if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        self.horizon = int(horizon)
        if not np.isfinite(solver_tolerance) or solver_tolerance <= 0:
            raise ValueError("solver_tolerance must be positive and finite")
        self.solver_tolerance = float(solver_tolerance)
        self.Q = self._cost_matrix(Q, self.nx, "Q", positive_definite=False)
        self.R = self._cost_matrix(R, self.nu, "R", positive_definite=True)
        self.Q_terminal = self._cost_matrix(
            Q_terminal, self.nx, "Q_terminal", positive_definite=False
        )
        self.state_lower = self._bounds(state_lower, self.nx, -np.inf)
        self.state_upper = self._bounds(state_upper, self.nx, np.inf)
        self.input_lower = self._bounds(input_lower, self.nu, -np.inf)
        self.input_upper = self._bounds(input_upper, self.nu, np.inf)
        if np.any(self.state_lower > self.state_upper) or np.any(
            self.input_lower > self.input_upper
        ):
            raise ValueError("Lower bounds cannot exceed upper bounds")
        if np.any(np.isposinf(self.state_lower)) or np.any(np.isneginf(self.state_upper)):
            raise ValueError("State bounds have an invalid infinity sign")
        if np.any(np.isposinf(self.input_lower)) or np.any(np.isneginf(self.input_upper)):
            raise ValueError("Input bounds have an invalid infinity sign")

        self._nstate = (self.horizon + 1) * self.nx
        self._nvar = self._nstate + self.horizon * self.nu
        self._neq = self._nstate
        state_weights = [self.Q] * self.horizon + [self.Q_terminal]
        self._state_weight = sparse.block_diag(
            [sparse.csc_matrix(weight) for weight in state_weights], format="csc"
        )
        self._P = sparse.block_diag(
            [sparse.csc_matrix(2.0 * weight) for weight in state_weights]
            + [sparse.csc_matrix(2.0 * self.R)] * self.horizon,
            format="csc",
        )
        self._P_dense = self._P.toarray()
        self._build_constraint_template()
        self._solver: Any | None = None

    @staticmethod
    def _cost_matrix(values: ArrayLike, size: int, name: str, positive_definite: bool) -> FloatArray:
        matrix = np.array(values, dtype=float, copy=True)
        if matrix.shape != (size, size) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} must be a finite ({size}, {size}) matrix")
        if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
            raise ValueError(f"{name} must be symmetric")
        matrix = 0.5 * (matrix + matrix.T)
        minimum = float(np.linalg.eigvalsh(matrix)[0])
        if minimum < -1e-12 or (positive_definite and minimum <= 0):
            required = "positive definite" if positive_definite else "positive semidefinite"
            raise ValueError(f"{name} must be {required}")
        return matrix

    @staticmethod
    def _bounds(values: ArrayLike | None, size: int, default: float) -> FloatArray:
        if values is None:
            return np.full(size, default)
        array = np.asarray(values, dtype=float)
        if array.ndim == 0:
            array = np.full(size, float(array))
        if array.shape != (size,) or np.any(np.isnan(array)):
            raise ValueError(f"Bounds must be scalar or shape ({size},), without NaN")
        return array.copy()

    def dynamics_matrix(self, eta: ArrayLike) -> FloatArray:
        parameter = self._vector(eta, self.neta, "eta")
        return self.A0 + np.einsum("p,pij->ij", parameter, self.A_directions)

    @staticmethod
    def _vector(values: ArrayLike, size: int, name: str) -> FloatArray:
        array = np.asarray(values, dtype=float)
        if array.shape != (size,) or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be a finite vector of shape ({size},)")
        return array.copy()

    def _reference(self, reference: ArrayLike | None) -> FloatArray:
        if reference is None:
            return np.zeros((self.horizon + 1, self.nx))
        values = np.asarray(reference, dtype=float)
        if values.shape == (self.nx,):
            values = np.tile(values, (self.horizon + 1, 1))
        if values.shape != (self.horizon + 1, self.nx) or not np.all(np.isfinite(values)):
            raise ValueError("reference must have shape (nx,) or (horizon+1, nx)")
        return values.copy()

    def _build_constraint_template(self) -> None:
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        # x[0] = measured state, then x[k+1] - A x[k] - B u[k] = 0.
        for i in range(self.nx):
            rows.append(i)
            cols.append(i)
            values.append(1.0)
        for k in range(self.horizon):
            for i in range(self.nx):
                row = (k + 1) * self.nx + i
                rows.append(row)
                cols.append((k + 1) * self.nx + i)
                values.append(1.0)
                for j in range(self.nx):
                    rows.append(row)
                    cols.append(k * self.nx + j)
                    values.append(-self.A0[i, j])
                for j in range(self.nu):
                    rows.append(row)
                    cols.append(self._nstate + k * self.nu + j)
                    values.append(-self.B[i, j])
        bound_lower: list[float] = []
        bound_upper: list[float] = []
        bounds: list[BoundConstraint] = []
        variable_metadata = [
            ("state", k, i, k * self.nx + i, self.state_lower[i], self.state_upper[i])
            for k in range(1, self.horizon + 1)
            for i in range(self.nx)
        ] + [
            ("input", k, i, self._nstate + k * self.nu + i, self.input_lower[i], self.input_upper[i])
            for k in range(self.horizon)
            for i in range(self.nu)
        ]
        for index, (kind, stage, component, variable, lower, upper) in enumerate(variable_metadata):
            row = self._neq + index
            rows.append(row)
            cols.append(variable)
            values.append(1.0)
            bound_lower.append(lower)
            bound_upper.append(upper)
            for side, value in (("lower", lower), ("upper", upper)):
                if np.isfinite(value):
                    bounds.append(BoundConstraint(kind, stage, component, side, row, variable, float(value)))
        self._constraint_matrix = sparse.csc_matrix(
            (values, (rows, cols)), shape=(self._neq + len(variable_metadata), self._nvar)
        )
        self._constraint_matrix.sort_indices()
        # Map coordinates to CSC data once. Explicit zeros must be preserved.
        coordinates = {
            (int(self._constraint_matrix.indices[index]), col): index
            for col in range(self._nvar)
            for index in range(self._constraint_matrix.indptr[col], self._constraint_matrix.indptr[col + 1])
        }
        self._dynamics_data_indices = np.array(
            [
                coordinates[((k + 1) * self.nx + i, k * self.nx + j)]
                for k in range(self.horizon)
                for i in range(self.nx)
                for j in range(self.nx)
            ],
            dtype=int,
        )
        self._base_constraint_data = self._constraint_matrix.data.copy()
        self._bound_lower = np.asarray(bound_lower)
        self._bound_upper = np.asarray(bound_upper)
        self._bounds_metadata = tuple(bounds)

    def _constraint_data(self, eta: FloatArray) -> FloatArray:
        values = self._base_constraint_data.copy()
        dynamics = self.dynamics_matrix(eta)
        values[self._dynamics_data_indices] = np.tile(-dynamics.ravel(), self.horizon)
        return values

    def _constraints_at(self, eta: FloatArray) -> sparse.csc_matrix:
        result = self._constraint_matrix.copy()
        result.data = self._constraint_data(eta)
        return result

    def solve(self, x0: ArrayLike, eta: ArrayLike, reference: ArrayLike | None = None) -> MPCSolution:
        initial = self._vector(x0, self.nx, "x0")
        parameter = self._vector(eta, self.neta, "eta")
        target = self._reference(reference)
        q = np.zeros(self._nvar)
        q[: self._nstate] = -2.0 * (self._state_weight @ target.ravel())
        b_eq = np.zeros(self._neq)
        b_eq[: self.nx] = initial
        lower = np.concatenate((b_eq, self._bound_lower))
        upper = np.concatenate((b_eq, self._bound_upper))
        constraint_data = self._constraint_data(parameter)
        if self._solver is None:
            matrix = self._constraint_matrix.copy()
            matrix.data = constraint_data
            self._solver = osqp.OSQP()
            self._solver.setup(
                P=sparse.triu(self._P, format="csc"),
                q=q,
                A=matrix,
                l=lower,
                u=upper,
                eps_abs=self.solver_tolerance,
                eps_rel=self.solver_tolerance,
                max_iter=20000,
                polishing=True,
                warm_starting=True,
                verbose=False,
            )
        else:
            self._solver.update(q=q, l=lower, u=upper, Ax=constraint_data)
        result = self._solver.solve(raise_error=False)
        primal_residual = float(result.info.prim_res)
        dual_residual = float(result.info.dual_res)
        if result.info.status_val != 1 or result.x is None or result.y is None:
            raise MPCSolveError(str(result.info.status), primal_residual, dual_residual)
        primal = np.asarray(result.x).copy()
        states = primal[: self._nstate].reshape(self.horizon + 1, self.nx).copy()
        inputs = primal[self._nstate :].reshape(self.horizon, self.nu).copy()
        errors = states - target
        objective = float(
            np.einsum("ki,ij,kj->", errors[:-1], self.Q, errors[:-1])
            + errors[-1] @ self.Q_terminal @ errors[-1]
            + np.einsum("ki,ij,kj->", inputs, self.R, inputs)
        )
        return MPCSolution(
            states=states,
            inputs=inputs,
            objective=objective,
            status=str(result.info.status),
            primal_residual=primal_residual,
            dual_residual=dual_residual,
            eta=parameter,
            initial_state=initial,
            reference=target,
            primal=primal,
            constraint_dual=np.asarray(result.y).copy(),
            iterations=int(result.info.iter),
            solve_time=float(result.info.solve_time),
            _owner_id=id(self),
        )

    def linearize(self, solution: MPCSolution) -> MPCSensitivity:
        """Differentiate a strongly regular fixed active set at a solved point.

        Weakly active constraints, rank-deficient constraint Jacobians and
        ill-conditioned KKT systems return supported=False without derivatives.
        This is a pointwise numerical check, not a neighborhood certificate.
        """
        if solution._owner_id != id(self):
            raise ValueError("solution was not generated by this LinearMPC instance")
        activity_tolerance = max(50.0 * self.solver_tolerance, 1e-8)
        multiplier_tolerance = max(10.0 * self.solver_tolerance, 1e-9)
        active: list[BoundConstraint] = []
        inactive: list[BoundConstraint] = []
        inactive_slacks: list[float] = []
        active_multipliers: list[float] = []
        rejection: str | None = None
        for bound in self._bounds_metadata:
            slack = bound.sign * (bound.bound - solution.primal[bound.variable_index])
            multiplier = bound.sign * solution.constraint_dual[bound.qp_row]
            if slack < -activity_tolerance:
                rejection = "Primal bound violation exceeds the activity tolerance"
            if slack <= activity_tolerance:
                active.append(bound)
                active_multipliers.append(float(multiplier))
                if multiplier <= multiplier_tolerance:
                    rejection = "Weakly active or inconsistent bound: strict complementarity is unsupported"
            else:
                inactive.append(bound)
                inactive_slacks.append(float(slack))
                # The opposite side of an active box has a negative oriented
                # multiplier, so only positive multipliers signal inconsistency.
                if multiplier > multiplier_tolerance:
                    rejection = "Inactive bound has a nonzero oriented multiplier"
        active_values = np.asarray(active_multipliers)
        slack_values = np.asarray(inactive_slacks)
        sensitivity = MPCSensitivity(
            supported=False,
            reason=rejection,
            active_set=tuple(active),
            inactive_set=tuple(inactive),
            inactive_slacks=slack_values,
            active_multipliers=active_values,
            min_inactive_slack=float(np.min(slack_values)) if slack_values.size else float("inf"),
            min_active_multiplier=float(np.min(active_values)) if active_values.size else float("inf"),
        )
        if rejection is not None:
            return sensitivity
        equality = self._constraints_at(solution.eta)[: self._neq].toarray()
        active_gradient = np.zeros((len(active), self._nvar))
        for index, bound in enumerate(active):
            active_gradient[index, bound.variable_index] = bound.sign
        constraint_gradient = np.vstack((equality, active_gradient))
        singular = linalg.svdvals(constraint_gradient)
        licq_tolerance = 100.0 * np.finfo(float).eps * max(constraint_gradient.shape) * singular[0]
        sensitivity.licq_smallest_singular_value = (
            float(singular[-1]) if constraint_gradient.shape[0] <= self._nvar else 0.0
        )
        if constraint_gradient.shape[0] > self._nvar or singular[-1] <= licq_tolerance:
            sensitivity.reason = "Active constraint gradients violate numerical LICQ"
            return sensitivity
        nconstraints = constraint_gradient.shape[0]
        matrix = np.block(
            [
                [self._P_dense, constraint_gradient.T],
                [constraint_gradient, np.zeros((nconstraints, nconstraints))],
            ]
        )
        singular_kkt = linalg.svdvals(matrix)
        rank_tolerance = 100.0 * np.finfo(float).eps * matrix.shape[0] * singular_kkt[0]
        sensitivity.kkt_rank = int(np.count_nonzero(singular_kkt > rank_tolerance))
        sensitivity.kkt_condition = (
            float(singular_kkt[0] / singular_kkt[-1]) if singular_kkt[-1] > 0 else float("inf")
        )
        if sensitivity.kkt_rank != matrix.shape[0] or sensitivity.kkt_condition > 1e12:
            sensitivity.reason = "KKT matrix is singular or too ill-conditioned for reliable sensitivity"
            return sensitivity
        kkt = KKTSystem(matrix, linalg.lu_factor(matrix, check_finite=False), sensitivity.kkt_condition)
        equality_dual = solution.constraint_dual[: self._neq]
        q = np.zeros(self._nvar)
        q[: self._nstate] = -2.0 * (self._state_weight @ solution.reference.ravel())
        stationarity = (
            self._P_dense @ solution.primal
            + q
            + equality.T @ equality_dual
            + active_gradient.T @ active_values
        )
        sensitivity.stationarity_residual = float(np.linalg.norm(stationarity, ord=np.inf))
        stationarity_scale = 1.0 + max(
            np.linalg.norm(self._P_dense @ solution.primal, ord=np.inf),
            np.linalg.norm(q, ord=np.inf),
            np.linalg.norm(equality.T @ equality_dual, ord=np.inf),
        )
        if sensitivity.stationarity_residual > activity_tolerance * stationarity_scale:
            sensitivity.reason = "Selected active set fails the stationarity check"
            return sensitivity
        rhs = np.zeros((matrix.shape[0], self.neta))
        for k in range(self.horizon):
            state_slice = slice(k * self.nx, (k + 1) * self.nx)
            equality_slice = slice((k + 1) * self.nx, (k + 2) * self.nx)
            for parameter, direction in enumerate(self.A_directions):
                # -F_eta: both signs are positive because dynamics use -A x.
                rhs[state_slice, parameter] += direction.T @ equality_dual[equality_slice]
                rhs[self._nvar + equality_slice.start : self._nvar + equality_slice.stop, parameter] = (
                    direction @ solution.states[k]
                )
        derivative = kkt.solve(rhs)
        primal_derivative = derivative[: self._nvar]
        input_derivative = primal_derivative[self._nstate :].reshape(self.horizon, self.nu, self.neta)
        slack_derivative = np.array(
            [-bound.sign * primal_derivative[bound.variable_index] for bound in inactive]
        ).reshape(len(inactive), self.neta)
        sensitivity.supported = True
        sensitivity.reason = None
        sensitivity.du_deta = input_derivative[0].copy()
        sensitivity.dstates_deta = primal_derivative[: self._nstate].reshape(
            self.horizon + 1, self.nx, self.neta
        )
        sensitivity.dinputs_deta = input_derivative
        sensitivity.dslack_deta = slack_derivative
        sensitivity.dmultiplier_deta = derivative[self._nvar + self._neq :].copy()
        sensitivity.linear_system_residual = float(np.linalg.norm(matrix @ derivative - rhs, ord=np.inf))
        sensitivity.kkt = kkt
        sensitivity.rhs_eta = rhs
        sensitivity.domega_deta = derivative
        return sensitivity
