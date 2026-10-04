"""Small development-only retrieval diagnostic; does not make certificate claims."""
from __future__ import annotations

import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

from dsa.control import LinearMPC
from dsa.estimation import FactorGradientCache, LinearResidualFactors, QuadraticPrior, solve_estimate


def controller():
    return LinearMPC(
        A0=0.8 * np.eye(2), A_directions=np.array([[[0.4, 0], [0, 0]], [[0, 0], [0, 0.4]]]),
        B=np.eye(2), Q=np.eye(2), R=0.4 * np.eye(2), Q_terminal=2 * np.eye(2), horizon=4,
        state_lower=[-2.0, -2.0], state_upper=[2.0, 2.0],
        input_lower=[-0.72, -0.72], input_upper=[0.72, 0.72], solver_tolerance=1e-9,
    )


def history(seed=11, alpha=0.5, truth=(0.30, -0.16), prior_precision=0.1, old_per_axis=30):
    rng = np.random.default_rng(seed)
    design = np.zeros((200, 2))
    design[:old_per_axis, 0] = 1.0
    design[old_per_axis:2 * old_per_axis, 1] = 1.0
    index = np.arange(200 - 2 * old_per_axis)
    design[2 * old_per_axis:, 0] = 0.025 * np.cos(0.17 * index)
    design[2 * old_per_axis:, 1] = 0.025 * np.sin(0.17 * index)
    eta_true = np.asarray(truth)
    targets = design @ eta_true + rng.uniform(-0.005, 0.005, 200)
    factors = LinearResidualFactors(design, targets, loss="quartic", alpha=alpha)
    prior = QuadraticPrior(np.zeros(2), prior_precision * np.eye(2))
    return factors, prior, eta_true


def signature_geometry(mpc, solution, delta_u=0.02):
    sensitivity = mpc.linearize(solution)
    if not sensitivity.supported:
        raise RuntimeError(sensitivity.reason)
    # Cmp is empty: all u / inactive slack / active multiplier rows are retained.
    blocks = [sensitivity.du_deta / delta_u]
    if len(sensitivity.inactive_set):
        blocks.append(sensitivity.dslack_deta / sensitivity.inactive_slacks[:, None])
    if len(sensitivity.active_set):
        blocks.append(sensitivity.dmultiplier_deta / sensitivity.active_multipliers[:, None])
    operator = np.vstack(blocks)
    _, singular, vt = np.linalg.svd(operator, full_matrices=False)
    return operator, singular, vt, sensitivity


def run(small=False):
    output = Path(__file__).resolve().parents[1] / "results" / ("dev_stage2_axes_small" if small else "dev_stage2_axes")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in [11, 12, 13]:
        old_per_axis = 60 if small else 30
        factors, prior, truth = history(seed, truth=(0.08, 0.15), prior_precision=1, old_per_axis=60) if small else history(seed)
        # The prior is the predictive anchor, shared by all control contexts.
        anchor = prior.mean.copy()
        cache = FactorGradientCache.from_factors(factors, anchor)
        hminus = prior.precision + cache.hessians.sum(axis=0)
        keys = -np.linalg.solve(hminus, cache.surrogate(anchor).T).T
        full = solve_estimate(factors, prior, initial=anchor)
        estimation_score = np.linalg.norm(keys, axis=1)
        for state in [[0.9, 0], [0, 0.9], [1.12, 0], [0, 1.12], [0.9, 0.12], [0.12, 0.9]]:
            mpc = controller()
            predicted = mpc.solve(state, anchor)
            operator, singular, vt, sensitivity = signature_geometry(mpc, predicted)
            full_action = mpc.solve(state, full.eta).inputs[0]
            for rank in [1, 2]:
                score = np.linalg.norm((np.diag(singular[:rank]) @ vt[:rank] @ keys.T).T, axis=1)
                for budget in [4, 8, 12, 20, 30, 40, 60]:
                    for method, support in {
                        "Proposed": np.lexsort((np.arange(200), -score))[:budget],
                        "Est": np.lexsort((np.arange(200), -estimation_score))[:budget],
                        "Recent": np.arange(200 - budget, 200),
                    }.items():
                        estimate = solve_estimate(factors, prior, initial=anchor, indices=support)
                        solution = mpc.solve(state, estimate.eta)
                        post = signature_geometry(mpc, solution)[-1]
                        records.append({
                            "seed": seed, "state": state, "rank": rank, "budget": budget, "method": method,
                            "eta": estimate.eta.tolist(), "full_eta": full.eta.tolist(),
                            "input_error": float(np.linalg.norm(solution.inputs[0] - full_action)),
                            "input_error_normalized": float(np.linalg.norm(solution.inputs[0] - full_action) / 0.02),
                            "selected_by_block": [int(np.sum(support < old_per_axis)), int(np.sum((support >= old_per_axis) & (support < 2 * old_per_axis))), int(np.sum(support >= 2 * old_per_axis))],
                            "query_1": vt[0].tolist(), "singular": singular.tolist(),
                            "pred_active": len(sensitivity.active_set), "posterior_active": len(post.active_set),
                            "selected_indices": support.tolist(),
                        })
    (output / "diagnostic.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    for record in records:
        if record["seed"] == 11 and record["rank"] == 2 and record["budget"] == 8:
            print(json.dumps({k:v for k,v in record.items() if k not in ("selected_indices", "full_eta")}, sort_keys=True))
    print(f"Saved {len(records)} dev-only records to {output}")


if __name__ == "__main__":
    import sys
    run(small="--small" in sys.argv)
