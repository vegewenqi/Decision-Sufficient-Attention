"""QP feasibility and fixed-active-set derivative checks against re-solves."""

import numpy as np
import pytest

from dsa.control import LinearMPC, MPCSolveError


def scalar_controller(**overrides):
    options = dict(
        A0=[[0.9]],
        A_directions=[[[0.2]]],
        B=[[1.0]],
        Q=[[1.0]],
        R=[[0.3]],
        Q_terminal=[[2.0]],
        horizon=4,
        state_lower=[-10.0],
        state_upper=[10.0],
        input_lower=[-10.0],
        input_upper=[10.0],
        solver_tolerance=1e-9,
    )
    options.update(overrides)
    return LinearMPC(**options)


def check_finite_difference(controller, solution, step=2e-5):
    derivative = controller.linearize(solution)
    assert derivative.supported, derivative.reason
    fd_inputs = np.empty_like(derivative.dinputs_deta)
    fd_states = np.empty_like(derivative.dstates_deta)
    fd_slacks = np.empty_like(derivative.dslack_deta)
    fd_multipliers = np.empty_like(derivative.dmultiplier_deta)
    for parameter in range(controller.neta):
        shift = np.zeros(controller.neta)
        shift[parameter] = step
        plus = controller.solve(solution.initial_state, solution.eta + shift, solution.reference)
        minus = controller.solve(solution.initial_state, solution.eta - shift, solution.reference)
        plus_derivative = controller.linearize(plus)
        minus_derivative = controller.linearize(minus)
        assert plus_derivative.supported, plus_derivative.reason
        assert minus_derivative.supported, minus_derivative.reason
        assert derivative.active_set == plus_derivative.active_set == minus_derivative.active_set
        fd_inputs[..., parameter] = (plus.inputs - minus.inputs) / (2 * step)
        fd_states[..., parameter] = (plus.states - minus.states) / (2 * step)
        fd_slacks[:, parameter] = (
            plus_derivative.inactive_slacks - minus_derivative.inactive_slacks
        ) / (2 * step)
        fd_multipliers[:, parameter] = (
            plus_derivative.active_multipliers - minus_derivative.active_multipliers
        ) / (2 * step)
    np.testing.assert_allclose(derivative.dinputs_deta, fd_inputs, atol=2e-6, rtol=3e-5)
    np.testing.assert_allclose(derivative.dstates_deta, fd_states, atol=2e-6, rtol=3e-5)
    np.testing.assert_allclose(derivative.dslack_deta, fd_slacks, atol=2e-6, rtol=3e-5)
    np.testing.assert_allclose(derivative.dmultiplier_deta, fd_multipliers, atol=3e-6, rtol=3e-5)
    assert derivative.stationarity_residual < 1e-6
    assert derivative.linear_system_residual < 1e-9
    # A previous solution can still be linearized after later OSQP updates.
    np.testing.assert_allclose(controller.linearize(solution).du_deta, derivative.du_deta)
    return derivative


def test_interior_solution_matches_one_step_analytic_controller():
    controller = scalar_controller(horizon=1)
    solution = controller.solve([0.4], [0.1], reference=[0.2])
    dynamics = 0.9 + 0.2 * 0.1
    expected_u = 2.0 * (0.2 - dynamics * 0.4) / (0.3 + 2.0)
    np.testing.assert_allclose(solution.inputs[0, 0], expected_u, atol=1e-9)
    derivative = check_finite_difference(controller, solution)
    assert not derivative.active_set
    np.testing.assert_allclose(derivative.du_deta, [[-2.0 * 0.2 * 0.4 / 2.3]], atol=1e-9)
    manual_cost = (
        (solution.states[0, 0] - 0.2) ** 2
        + 2.0 * (solution.states[1, 0] - 0.2) ** 2
        + 0.3 * solution.inputs[0, 0] ** 2
    )
    assert solution.objective == pytest.approx(manual_cost)


def test_multiple_parameters_and_reusable_kkt_rhs():
    controller = LinearMPC(
        A0=[[1.0, 0.2], [0.0, 0.94]],
        A_directions=[[[0.0, 0.0], [0.0, 0.1]], [[0.0, 0.0], [0.04, 0.0]]],
        B=[[0.0], [0.2]],
        Q=np.diag([8.0, 1.0]),
        R=[[0.25]],
        Q_terminal=np.diag([12.0, 2.0]),
        horizon=5,
        state_lower=[-10.0, -10.0],
        state_upper=[10.0, 10.0],
        input_lower=[-10.0],
        input_upper=[10.0],
        solver_tolerance=1e-9,
    )
    reference = np.column_stack((np.linspace(0.2, 0.0, 6), np.zeros(6)))
    solution = controller.solve([0.4, -0.1], [0.35, -0.25], reference)
    derivative = check_finite_difference(controller, solution)
    assert derivative.du_deta.shape == (1, 2)
    assert derivative.kkt is not None
    rhs = np.column_stack((derivative.rhs_eta, np.ones(derivative.kkt.matrix.shape[0])))
    result = derivative.kkt.solve(rhs)
    np.testing.assert_allclose(derivative.kkt.matrix @ result, rhs, atol=1e-10)
    np.testing.assert_allclose(result[:, :2], derivative.domega_deta, atol=1e-12)


@pytest.mark.parametrize("sign,side", [(1.0, "lower"), (-1.0, "upper")])
def test_active_input_bound_multiplier_sign_and_derivative(sign, side):
    controller = scalar_controller(input_lower=[-0.1], input_upper=[0.1])
    solution = controller.solve([sign], [0.0])
    derivative = check_finite_difference(controller, solution)
    first_input = [c for c in derivative.active_set if c.kind == "input" and c.stage == 0]
    assert len(first_input) == 1 and first_input[0].side == side
    assert np.all(derivative.active_multipliers > 0)
    np.testing.assert_allclose(solution.inputs[0], [-0.1 * sign], atol=1e-9)
    np.testing.assert_allclose(derivative.du_deta, 0.0, atol=1e-9)


@pytest.mark.parametrize("sign,side", [(1.0, "upper"), (-1.0, "lower")])
def test_active_state_bound_and_unconstrained_initial_state(sign, side):
    controller = scalar_controller(state_lower=[-0.4], state_upper=[0.4])
    solution = controller.solve([0.5 * sign], [0.0], reference=[2.0 * sign])
    derivative = check_finite_difference(controller, solution)
    assert all(c.kind == "state" and c.side == side for c in derivative.active_set)
    assert len(derivative.active_set) == controller.horizon
    assert np.all(derivative.active_multipliers > 0)
    np.testing.assert_allclose(solution.states[0], [0.5 * sign], atol=1e-9)
    np.testing.assert_allclose(solution.states[1:], 0.4 * sign, atol=1e-9)
    np.testing.assert_allclose(derivative.du_deta, [[-0.1 * sign]], atol=1e-9)


def test_parameter_update_preserves_zero_dynamics_entries_and_warm_start_template():
    options = dict(
        A0=[[0.9, 0.0], [0.0, 0.8]],
        A_directions=[[[0.0, 0.4], [0.2, 0.0]]],
        B=[[0.2], [1.0]],
        Q=np.eye(2),
        R=[[0.5]],
        Q_terminal=np.eye(2),
        horizon=3,
        state_lower=[-5.0, -5.0],
        state_upper=[5.0, 5.0],
        input_lower=[-5.0],
        input_upper=[5.0],
        solver_tolerance=1e-9,
    )
    controller = LinearMPC(**options)
    controller.solve([0.5, -0.2], [0.0])
    solver_id = id(controller._solver)
    indices = controller._constraint_matrix.indices.copy()
    indptr = controller._constraint_matrix.indptr.copy()
    updated = controller.solve([0.5, -0.2], [0.7], reference=[0.1, 0.2])
    fresh = LinearMPC(**options).solve([0.5, -0.2], [0.7], reference=[0.1, 0.2])
    assert id(controller._solver) == solver_id
    np.testing.assert_array_equal(controller._constraint_matrix.indices, indices)
    np.testing.assert_array_equal(controller._constraint_matrix.indptr, indptr)
    np.testing.assert_allclose(updated.inputs, fresh.inputs, atol=1e-8)
    dynamics = controller.dynamics_matrix(updated.eta)
    np.testing.assert_allclose(
        updated.states[1:], updated.states[:-1] @ dynamics.T + updated.inputs @ controller.B.T, atol=1e-8
    )
    check_finite_difference(controller, updated)


def test_weakly_active_bound_is_rejected_instead_of_returning_false_derivative():
    controller = scalar_controller(input_lower=[0.0])
    solution = controller.solve([0.0], [0.0])
    derivative = controller.linearize(solution)
    assert not derivative.supported
    assert "strict complementarity" in derivative.reason
    assert derivative.du_deta is None
    assert derivative.kkt is None


def test_fixed_input_bound_is_not_misidentified_as_regular_two_sided_activity():
    controller = scalar_controller(input_lower=[0.0], input_upper=[0.0])
    solution = controller.solve([0.4], [0.0])
    derivative = controller.linearize(solution)
    assert not derivative.supported
    assert derivative.du_deta is None


def test_infeasible_problem_does_not_supply_an_action():
    controller = scalar_controller(
        state_lower=[-0.1], state_upper=[0.1], input_lower=[-0.01], input_upper=[0.01]
    )
    with pytest.raises(MPCSolveError, match="infeasible"):
        controller.solve([2.0], [0.0])
