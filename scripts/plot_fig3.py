"""Fig. 3 draft from an ASV comparison run directory."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from dsa.evaluation.asv_methods import make_route

COLORS = {"Full": "#555555", "Arrival": "#e87ba4", "Recent-k": "#eb6834", "Proposed": "#2a78d6"}
MARKERS = {"Full": "D", "Arrival": "v", "Recent-k": "s", "Proposed": "o"}
LABELS = {"Full": "Full", "Arrival": "Arrival", "Recent-k": "Recent-$k$", "Proposed": "Proposed"}


def plot_fig3(run: Path):
    df = pd.read_pickle(run / "rows.pkl")
    config = json.loads((run / "config.json").read_text())
    route = make_route(config)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "serif", "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.3, 1, 1]})
    L_max = df.history_length.max()
    ax = axes[0]
    normals = np.column_stack((-np.sin(route.headings), np.cos(route.headings)))
    for sign in (1, -1):
        edge = route.points + sign * route.half_widths[:, None] * normals
        ax.plot(*edge.T, color="0.45", lw=0.7)
    seed = sorted(df.seed.unique())[0]
    for method in ("Arrival", "Recent-k", "Proposed"):
        d = df[(df.method == method) & (df.seed == seed) & (df.history_length == L_max)]
        xy = np.array(d.x.tolist())
        ax.plot(xy[:, 0], xy[:, 1], color=COLORS[method], lw=1.1, label=LABELS[method], zorder=4)
    d = df[(df.method == "Proposed") & (df.seed == seed) & (df.history_length == L_max)]
    xy = np.array(d.x.tolist())
    lat = d.lateral_ratio.to_numpy()
    worst = int(np.argmax(lat))
    ax.scatter(*xy[worst, :2], s=14, facecolor="none", edgecolor="#c0392b", zorder=5)
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.set_title(f"(a) route, $L={L_max}$", loc="left", fontsize=8)
    lengths = sorted(df.history_length.unique())
    prop = df[df.method == "Proposed"]
    retained = [100 * np.median(prop[prop.history_length == L].loaded / prop[prop.history_length == L]["count"]) for L in lengths]
    certified = [100 * prop[prop.history_length == L].certified.mean() for L in lengths]
    axes[1].plot(lengths, retained, color=COLORS["Proposed"], marker="o", ms=3, label="retained (median)")
    axes[1].plot(lengths, certified, color=COLORS["Proposed"], marker="s", ms=3, ls="--", label="certified release")
    axes[1].set_xscale("log")
    axes[1].set_xticks(lengths, [str(L) for L in lengths])
    axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("history length $L_t$ [blocks]")
    axes[1].set_ylabel("[%]")
    axes[1].legend(frameon=False, fontsize=6)
    axes[1].set_title("(b) Proposed", loc="left", fontsize=8)
    for method in COLORS:
        d = df[df.method == method]
        if d.empty:
            continue
        p95 = [d[d.history_length == L].total_ms.quantile(0.95) for L in lengths]
        axes[2].plot(lengths, p95, color=COLORS[method], marker=MARKERS[method], ms=3, label=LABELS[method])
    axes[2].axhline(config["execution"]["deadline_ms"], color="#c0392b", ls=":", lw=0.8)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xticks(lengths, [str(L) for L in lengths])
    axes[2].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].set_xlabel("history length $L_t$ [blocks]")
    axes[2].set_ylabel("P95 step time [ms]")
    axes[2].legend(frameon=False, fontsize=6)
    axes[2].set_title("(c) latency", loc="left", fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(run / f"fig3_asv.{suffix}", dpi=300)
    plt.close(fig)


def publish(run: Path, stem: str) -> None:
    """Copy the redrawn figure to Paper/generated, where the filled manuscript includes it."""
    import shutil
    target = ROOT / "Paper" / "generated"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / f"{stem}.pdf", target / f"{stem}.pdf")
    print(f"saved {run / (stem + '.png')} and {target / (stem + '.pdf')}")


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "stage5_asv_test"
    plot_fig3(run)
    publish(run, "fig3_asv")
