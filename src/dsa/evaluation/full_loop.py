"""A causal Full-history closed loop for the first implementation milestone.

This is a functionality demonstration, not an attention comparison or a
certified safe/real-time controller. Timings are diagnostic only.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from dsa.control import LinearMPC
from dsa.estimation import LinearResidualFactors, QuadraticPrior, solve_estimate
from dsa.models.convex import generate_observations, reference_at, system_matrix


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def runtime_metadata(config: dict, project_root: Path) -> dict:
    sources = sorted((project_root / "src" / "dsa").rglob("*.py"))
    sources += sorted((project_root / "scripts").glob("*.py"))
    sources += [project_root / "requirements-lock.txt", project_root / "pyproject.toml"]
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "executable": sys.executable,
        "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "scipy", "osqp", "casadi", "matplotlib", "pandas")},
        "threads": {name: os.environ.get(name) for name in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "source_sha256": {str(path.relative_to(project_root)).replace("\\", "/"):
                          hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sources if path.exists()},
        "scope": "Stage 1: Full-history functionality smoke; no omission certification, robust release verifier, or deadline claim.",
        "timing": "Wall time for causal factor construction, estimation, MPC and KKT sensitivity; excludes setup, one warm-up, simulation, logging and plotting.",
    }


def make_controller(config: dict) -> LinearMPC:
    model, mpc = config["model"], config["mpc"]
    return LinearMPC(A0=np.asarray(model["A0"]), A_directions=np.asarray(model["A_directions"]),
                     B=np.asarray(model["B"]), **{key: np.asarray(mpc[key]) for key in
                     ("Q", "R", "Q_terminal", "state_lower", "state_upper", "input_lower", "input_upper")},
                     horizon=mpc["horizon"], solver_tolerance=mpc["solver_tolerance"])


def box_violation(value: np.ndarray, lower, upper) -> float:
    return float(max(0.0, np.max(np.asarray(lower) - value), np.max(value - np.asarray(upper))))


def run_full_loop(config: dict, output: Path, project_root: Path, plot: bool = True) -> dict:
    if config["steps"] < 1 or config["initial_history"] < 1:
        raise ValueError("steps and initial_history must be positive")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory; preserving existing run: {output}")
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    manifest = runtime_metadata(config, project_root)
    manifest["status"] = "running"
    write_json(output / "manifest.json", manifest)
    rows = []
    try:
        model, estimator, mpc = config["model"], config["estimator"], config["mpc"]
        eta_true = np.asarray(model["eta_true"], dtype=float)
        x = np.asarray(model["x0"], dtype=float)
        A_true, B = system_matrix(model, eta_true), np.asarray(model["B"], dtype=float)
        designs, targets = generate_observations(config, config["seed"])
        prior = QuadraticPrior(estimator["prior_mean"], estimator["prior_precision"])
        controller = make_controller(config)
        estimates, actions, states, references, sensitivities = [], [], [x.copy()], [], []

        def factors_at(count):
            return LinearResidualFactors(designs[:count], targets[:count], loss=estimator["loss"],
                                         alpha=estimator["alpha"], delta=estimator["delta"])

        def estimate(factors, initial):
            result = solve_estimate(factors, prior, initial=initial, tolerance=estimator["tolerance"],
                                    max_iterations=estimator["max_iterations"])
            if not result.converged:
                raise RuntimeError(f"Estimator did not converge: gradient norm {result.gradient_norm:.3g}")
            return result

        # Warm-up uses only the initial record, never future observations.
        previous_eta = estimate(factors_at(config["initial_history"]), prior.mean).eta
        warm = controller.solve(x, previous_eta, reference_at(config, 0))
        controller.linearize(warm)

        with (output / "steps.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = None
            for step in range(config["steps"]):
                reference = reference_at(config, step)
                count = config["initial_history"] + step + 1
                started = perf_counter()
                factors = factors_at(count)
                estimated = estimate(factors, previous_eta)
                after_estimate = perf_counter()
                solved = controller.solve(x, estimated.eta, reference)
                after_mpc = perf_counter()
                sensitivity = controller.linearize(solved)
                finished = perf_counter()
                action = solved.inputs[0].copy()
                next_state = A_true @ x + B @ action
                deviation = x - reference
                stage_cost = float(deviation @ np.asarray(mpc["Q"]) @ deviation + action @ np.asarray(mpc["R"]) @ action)
                row = {
                    "step": step, "time_s": step * config["sample_time"], "history_count": count,
                    "loaded_factors": count, "estimator_iterations": estimated.iterations,
                    "gradient_norm": estimated.gradient_norm,
                    "eta_error": float(np.linalg.norm(estimated.eta - eta_true)),
                    "mpc_status": solved.status, "mpc_primal_residual": solved.primal_residual,
                    "mpc_dual_residual": solved.dual_residual, "mpc_objective": solved.objective,
                    "kkt_supported": bool(sensitivity.supported), "kkt_reason": sensitivity.reason,
                    "active_count": len(sensitivity.active_set),
                    "state_violation": box_violation(next_state, mpc["state_lower"], mpc["state_upper"]),
                    "input_violation": box_violation(action, mpc["input_lower"], mpc["input_upper"]),
                    "stage_cost": stage_cost,
                    "estimation_ms": 1000 * (after_estimate - started),
                    "mpc_ms": 1000 * (after_mpc - after_estimate),
                    "sensitivity_ms": 1000 * (finished - after_mpc),
                    "total_ms": 1000 * (finished - started),
                }
                for index, value in enumerate(x):
                    row[f"x_{index}"] = float(value)
                for index, value in enumerate(action):
                    row[f"u_{index}"] = float(value)
                for index, value in enumerate(estimated.eta):
                    row[f"eta_{index}"] = float(value)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
                estimates.append(estimated.eta.copy())
                actions.append(action)
                references.append(reference)
                sensitivities.append(sensitivity.du_deta.copy() if sensitivity.supported else
                                     np.full((B.shape[1], eta_true.size), np.nan))
                states.append(next_state)
                x, previous_eta = next_state, estimated.eta

        trajectory = {"states": np.asarray(states), "inputs": np.asarray(actions),
                      "estimates": np.asarray(estimates), "references": np.asarray(references),
                      "du_deta": np.asarray(sensitivities), "observation_design": designs,
                      "observations": targets, "eta_true": eta_true}
        np.savez_compressed(output / "trajectory.npz", **trajectory)
        violations = np.array([max(row["state_violation"], row["input_violation"]) for row in rows])
        max_state = max(box_violation(np.asarray(states), mpc["state_lower"], mpc["state_upper"]), 0.0)
        times = np.array([row["total_ms"] for row in rows])
        summary = {
            "experiment": config["name"], "stage": 1, "method": "Full", "seed": config["seed"],
            "steps": len(rows), "loss": estimator["loss"],
            "history_start": rows[0]["history_count"], "history_end": rows[-1]["history_count"],
            "mpc_solved_steps": sum(row["mpc_status"].lower() == "solved" for row in rows),
            "estimator_converged_steps": len(rows),
            "kkt_supported_steps": sum(row["kkt_supported"] for row in rows),
            "active_constraint_steps": sum(row["active_count"] > 0 for row in rows),
            "max_estimator_gradient_norm": max(row["gradient_norm"] for row in rows),
            "max_mpc_primal_residual": max(row["mpc_primal_residual"] for row in rows),
            "max_mpc_dual_residual": max(row["mpc_dual_residual"] for row in rows),
            "max_state_violation": max_state,
            "max_input_violation": max(row["input_violation"] for row in rows),
            "constraint_violating_steps": int(np.sum(violations > config["audit_tolerance"])),
            "audit_tolerance": config["audit_tolerance"],
            "tracking_rmse_position": float(np.sqrt(np.mean((trajectory["states"][:-1, 0] - trajectory["references"][:, 0]) ** 2))),
            "total_stage_cost": float(sum(row["stage_cost"] for row in rows)),
            "final_state": x.tolist(), "final_reference": references[-1].tolist(),
            "final_tracking_error": float(np.linalg.norm(x - references[-1])),
            "true_eta": eta_true.tolist(), "final_eta": previous_eta.tolist(),
            "final_eta_error": float(np.linalg.norm(previous_eta - eta_true)),
            "diagnostic_time_ms": {"median": float(np.median(times)), "p95": float(np.quantile(times, 0.95)),
                                   "max": float(np.max(times))},
            "claim": "Functionality smoke only; no attention benefit, omission certificate, robust safety or real-time claim.",
        }
        summary["passed"] = bool(summary["mpc_solved_steps"] == len(rows)
                                 and max_state <= config["audit_tolerance"]
                                 and summary["constraint_violating_steps"] == 0)
        write_json(output / "summary.json", summary)
        if plot:
            plot_run(output, config, trajectory, rows)
        manifest["status"] = "completed" if summary["passed"] else "checks_failed"
        manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", manifest)
        return summary
    except Exception as error:
        manifest.update(status="failed", completed_steps=len(rows), error=f"{type(error).__name__}: {error}")
        write_json(output / "manifest.json", manifest)
        raise


def plot_run(output: Path, config: dict, data: dict, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
    time = np.arange(config["steps"]) * config["sample_time"]
    state_time = np.arange(config["steps"] + 1) * config["sample_time"]
    for index, title in enumerate(("Position tracking", "Velocity")):
        axis = axes[0, index]
        axis.plot(state_time, data["states"][:, index], label="Plant")
        axis.step(time, data["references"][:, index], where="post", color="0.4", linestyle="--", label="Reference")
        for bound in (config["mpc"]["state_lower"][index], config["mpc"]["state_upper"][index]):
            axis.axhline(bound, color="#bb6655", linestyle=":", linewidth=1)
        axis.set_title(title)
        axis.legend(loc="best")
    axes[0, 2].step(time, data["inputs"][:, 0], where="post", color="#bc6c25")
    for bound in (config["mpc"]["input_lower"][0], config["mpc"]["input_upper"][0]):
        axes[0, 2].axhline(bound, color="#bb6655", linestyle=":", linewidth=1)
    axes[0, 2].set_title("First control input")
    for index, color in enumerate(("#176b87", "#bc6c25")):
        axes[1, 0].plot(time, data["estimates"][:, index], color=color, label=f"Estimated eta[{index}]")
        axes[1, 0].axhline(data["eta_true"][index], color=color, linestyle="--", linewidth=1)
    axes[1, 0].set_title("Full-history parameter estimates")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].semilogy(time, [max(row["eta_error"], 1e-15) for row in rows], color="#176b87")
    axes[1, 1].set_title("Parameter error norm")
    for name, color in (("estimation_ms", "#176b87"), ("mpc_ms", "#bc6c25"), ("sensitivity_ms", "#6a994e")):
        axes[1, 2].plot(time, [row[name] for row in rows], label=name.removesuffix("_ms"), color=color, linewidth=1)
    axes[1, 2].set_title("Diagnostic computation time [ms]")
    axes[1, 2].legend(fontsize=8)
    for axis in axes.flat:
        axis.set_xlabel("Time [s]")
        axis.grid(alpha=0.2)
    fig.suptitle(f"Stage 1 | Full-history convex MPC | {config['estimator']['loss']} | seed {config['seed']}", fontsize=14)
    fig.savefig(output / "overview.png", dpi=160)
    fig.savefig(output / "overview.svg")
    plt.close(fig)
