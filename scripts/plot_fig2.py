"""Draw the Fig. 2 draft from a stage-2 run directory."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"Proposed": "#2a78d6", "Recent-k": "#eb6834", "Est-k": "#1baf7a"}
MARKERS = {"Proposed": "o", "Recent-k": "s", "Est-k": "^"}
LABELS = {"Proposed": "Proposed", "Recent-k": "Recent-$k$", "Est-k": "Est-$k$"}
BLOCKS = [("damping block", "#e9e4f5"), ("stiffness block", "#fbe7d6")]


def pick_episode(episodes, seed=None, context="setpoint"):
    candidates = [e for e in episodes if e["context"] == context and (seed is None or e["seed"] == seed)]
    return candidates[0]


def plot_fig2(run: Path, seed=None, context="setpoint") -> None:
    episodes = json.loads((run / "episodes.json").read_text(encoding="utf-8"))
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    episode = pick_episode(episodes, seed, context)
    steps, labels = episode["steps"], np.asarray(episode["labels"])
    t = np.array([s["t"] for s in steps]) * config["model"]["dt"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "font.family": "serif", "mathtext.fontset": "cm"})
    fig = plt.figure(figsize=(3.5, 4.6), constrained_layout=True)
    grid = fig.add_gridspec(3, 1, height_ratios=[1.6, 1.0, 1.0])
    ax_a = fig.add_subplot(grid[0])
    methods = ["Proposed", "Est-k", "Recent-k"]
    n_max = steps[-1]["count"]
    n_info = int(np.flatnonzero(labels <= 1).max()) + 1  # informative blocks occupy the oldest indices
    tail_height = 22.0

    def y_of(index):  # informative blocks linear, the weak/recent tail compressed
        index = np.asarray(index, dtype=float)
        return np.where(index < n_info, index, n_info + tail_height * (index - n_info) / (n_max - n_info))

    lane = n_info + tail_height + 12
    for lane_index, method in enumerate(methods):
        offset = (len(methods) - 1 - lane_index) * lane
        for label, (name, shade) in enumerate(BLOCKS):
            idx = np.flatnonzero(labels == label)
            ax_a.axhspan(offset + idx.min() - 0.5, offset + idx.max() + 0.5, color=shade, lw=0, zorder=0)
        ax_a.axhspan(offset + n_info - 0.5, offset + n_info + tail_height, color="#f2f2f0", lw=0, zorder=0)
        for s, time in zip(steps, t):
            support = np.asarray(s[f"support_{method}"])
            ax_a.scatter(np.full(support.size, time), offset + y_of(support), s=1.5, marker="s",
                         color=COLORS[method], linewidths=0, zorder=2)
        ax_a.text(t[-1] + 0.2, offset + (n_info + tail_height) / 2, LABELS[method], va="center",
                  ha="left", fontsize=7, color="0.15")
    ax_a.set_yticks([])
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xlim(t[0] - 0.1, t[-1] + 1.5)
    ax_a.set_ylim(-3, len(methods) * lane - 8)
    plt.setp(ax_a.get_xticklabels(), visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=shade) for _, shade in BLOCKS]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#f2f2f0"))
    ax_a.legend(handles, [name for name, _ in BLOCKS] + ["weak/recent (compressed)"], loc="upper left",
                fontsize=6, frameon=False, ncol=3, bbox_to_anchor=(-0.02, 1.14), handlelength=1.0,
                columnspacing=0.8)
    ax_a.set_title("(a)", loc="left", fontsize=8, pad=11)

    ax_b = fig.add_subplot(grid[1], sharex=ax_a)
    bound = np.array([s["E"] for s in steps])
    actual = np.array([s.get("e_psi_actual", np.nan) for s in steps])
    threshold = 1.0 - config["attention"]["beta"]
    ax_b.semilogy(t, bound, color=COLORS["Proposed"], lw=1.2, label=r"bound $\bar E_t$")
    ax_b.semilogy(t, np.maximum(actual, 1e-6), color="0.25", lw=1.0, ls="--", label=r"realized $e_{\Psi,t}^{\rm act}$")
    ax_b.axhline(threshold, color="#c0392b", lw=0.8, ls=":", label=r"$1-\beta_t$")
    ax_b.set_ylabel("normalized signature", fontsize=7)
    ax_b.legend(fontsize=6, frameon=False, loc="lower left", ncol=3)
    ax_b.set_ylim(1e-4, 3)
    ax_b.set_title("(b)", loc="left", fontsize=8)
    plt.setp(ax_b.get_xticklabels(), visible=False)

    ax_c = fig.add_subplot(grid[2], sharex=ax_a)
    for method in methods:
        err = np.maximum([s[f"err_{method}"] for s in steps], 1e-4)
        ax_c.semilogy(t, err, color=COLORS[method], lw=1.0, marker=MARKERS[method], ms=2.2,
                      markevery=3, label=LABELS[method])
    ax_c.axhline(1.0, color="0.4", lw=0.6, ls=":")
    ax_c.text(t[0], 1.15, r"$\delta_{u}$", fontsize=6, color="0.3")
    ax_c.set_ylabel(r"$|u_t-u_t^{\rm F}|/\delta_u$", fontsize=7)
    ax_c.set_xlabel("time [s]", fontsize=7)
    ax_c.set_ylim(1e-4, 200)
    ax_c.legend(fontsize=6, frameon=False, loc="lower right", ncol=3)
    ax_c.set_title("(c)", loc="left", fontsize=8)
    for axis in (ax_a, ax_b, ax_c):
        axis.tick_params(labelsize=6.5)
    for suffix in ("png", "pdf"):
        fig.savefig(run / f"fig2_convex.{suffix}", dpi=300)
    plt.close(fig)


def publish(run: Path, stem: str) -> None:
    """Copy the redrawn figure to Paper/generated, where the filled manuscript includes it."""
    import shutil
    target = ROOT / "Paper" / "generated"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / f"{stem}.pdf", target / f"{stem}.pdf")
    print(f"saved {run / (stem + '.png')} and {target / (stem + '.pdf')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=ROOT / "results" / "stage5_convex_test",
                        help="result directory (default: the final paper run)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--context", default="setpoint")
    args = parser.parse_args()
    plot_fig2(args.run, args.seed, args.context)
    publish(args.run, "fig2_convex")
