"""Stage 3: Full-history ASV closed loop at the configured history lengths, with plots."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsa.evaluation.asv_loop import run_full
from dsa.evaluation.convex_benchmark import save
from dsa.evaluation.full_loop import runtime_metadata
from dsa.models.asv import ETA_NAMES


def channel_edges(route):
    normals = np.column_stack((-np.sin(route.headings), np.cos(route.headings)))
    w = route.half_widths[:, None]
    return route.points + w * normals, route.points - w * normals


def plot_runs(runs, config, output: Path):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), constrained_layout=True)
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    route = runs[0]["route"]
    left, right = channel_edges(route)
    ax = axes[0, 0]
    ax.plot(*left.T, color="0.4", lw=0.8)
    ax.plot(*right.T, color="0.4", lw=0.8)
    ax.plot(*route.points.T, color="0.7", lw=0.6, ls="--")
    for run, color in zip(runs, colors):
        ax.plot(run["x"][:, 0], run["x"][:, 1], color=color, lw=1.0, label=f"L={run['history_length']}")
    ax.set_aspect("equal")
    ax.set_title("Full-history MPC: trajectory and channel")
    ax.legend(frameon=False)
    dt = config["vessel"]["dt"]
    for run, color in zip(runs, colors):
        t = np.arange(len(run["x"])) * dt
        axes[0, 1].plot(t, np.abs(run["lateral"]) / run["width"], color=color, lw=0.9)
        axes[0, 2].plot(t, run["u"][:, 0], color=color, lw=0.9)
        axes[0, 2].plot(t, run["u"][:, 1], color=color, lw=0.9, ls=":")
        axes[1, 0].plot(t, run["x"][:, 3], color=color, lw=0.9)
        axes[1, 1].plot(t, run["x"][:, 5], color=color, lw=0.9)
        err = np.abs(run["eta"] - run["eta_true"])
        axes[1, 2].semilogy(t, np.maximum(err.max(axis=1), 1e-5), color=color, lw=0.9)
    axes[0, 1].axhline(1, color="#c0392b", ls=":", lw=0.8)
    axes[0, 1].set_title("|lateral error| / channel half-width")
    axes[0, 2].axhline(config["mpc"]["thrust_max"], color="#c0392b", ls=":", lw=0.8)
    axes[0, 2].set_title("thrust T_L (solid), T_R (dotted) [N]")
    axes[1, 0].set_title("surge speed [m/s]")
    yaw = config["mpc"]["yaw_rate_max"]
    for b in (-yaw, yaw):
        axes[1, 1].axhline(b, color="#c0392b", ls=":", lw=0.8)
    axes[1, 1].set_title("yaw rate [rad/s]")
    axes[1, 2].set_title("max |eta_hat - eta_true| (Full)")
    for axis in axes.flat[1:]:
        axis.set_xlabel("time [s]")
    fig.savefig(output / "asv_full_overview.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "asv.json")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (args.output or ROOT / "results" / f"stage3_asv_full_seed{args.seed}_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    save(output / "config.json", config)
    runs, summary = [], {}
    for L in config["history_lengths"]:
        run = run_full(config, args.seed, L)
        runs.append(run)
        x = run["x"]
        summary[str(L)] = {
            "steps": int(len(x)), "max_lateral_over_width": float(np.max(np.abs(run["lateral"]) / run["width"])),
            "channel_violations": int(np.sum(np.abs(run["lateral"]) > run["width"])),
            "max_yaw_rate": float(np.abs(x[:, 5]).max()), "max_speed": float(x[:, 3].max()),
            "thrust_saturated_fraction": float(np.mean(np.any(run["u"] >= config["mpc"]["thrust_max"] - 1e-3, axis=1))),
            "tracking_cost": float(run["stage_cost"].sum()),
            "eta_final": dict(zip(ETA_NAMES, map(float, run["eta"][-1]))),
            "mpc_solve_ms_median": float(np.median(run["solve_ms"])), "mpc_solve_ms_p95": float(np.quantile(run["solve_ms"], 0.95)),
            "full_estimate_ms_median": float(np.median(run["est_ms"])),
            "ipopt_all_succeeded": all(s == "Solve_Succeeded" for s in run["status"]),
        }
        np.savez_compressed(output / f"full_L{L}.npz", **{k: v for k, v in run.items() if k not in ("route", "status")})
    save(output / "summary.json", summary)
    manifest = runtime_metadata(config, ROOT)
    manifest["scope"] = "Stage 3: Full-history ASV baseline"
    save(output / "manifest.json", manifest)
    plot_runs(runs, config, output)
    print(json.dumps(summary, indent=1))
    print(f"Saved run: {output}")


if __name__ == "__main__":
    main()
