"""Fig. 3: accuracy along the route, route map, retrieved history, latency, time breakdown."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DSA_ROOT", Path(__file__).resolve().parents[1]))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from dsa.evaluation.asv_methods import make_route

# ---- style (edit here) ------------------------------------------------------
COLORS = {"Full": "#555555", "Arrival": "#e87ba4", "Recent-k": "#eb6834", "Proposed": "#2a78d6"}
MARKERS = {"Full": "D", "Arrival": "v", "Recent-k": "s", "Proposed": "o"}
LABELS = {"Full": "Full", "Arrival": "Arrival", "Recent-k": "Recent-$k$", "Proposed": "Proposed"}
METHODS = ("Full", "Arrival", "Recent-k", "Proposed")
ONLINE = ("Arrival", "Recent-k", "Proposed")
PARTS = [("estimate_ms", "estimate", "#d9dadb"), ("mpc_ms", "MPC", "#86abe0b5"),
         ("keys_ms", "retrieve", "#cca5d4bd"), ("certify_ms", "certify", "#e6b787a0"),
         ("verify_ms", "verify", "#9fc3a5b3"), ("other_ms", "other", "#d0d0d0")]
FIGSIZE = (8.0, 3.2)
FONT = 7.2
ERROR_FLOOR = 1e-3
L_REF = 3200
TURN_SHADE = "#efeded"


def turn_mask(route, xy):
    """True where the vessel is in one of the narrow turn sections."""
    narrowest = route.half_widths.min() + 1e-9
    s_prev, out = 0.0, []
    for p in xy:
        s_prev = route.project(p, s_prev)
        out.append(route.sample(s_prev)[2] <= narrowest)
    return np.asarray(out)


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def log_axis_lengths(ax, lengths):
    ax.set_xscale("log")
    ax.set_xticks(lengths, [str(L) for L in lengths])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(lengths[0] / 1.4, lengths[-1] * 1.4)
    ax.set_xlabel("history length $L_t$ [blocks]")


def plot(run: Path, out: Path):
    df = pd.read_pickle(run / "rows.pkl")
    cfg = json.loads((run / "config.json").read_text())
    route = make_route(cfg)
    dt, deadline = cfg["vessel"]["dt"], cfg["execution"]["deadline_ms"]
    lengths = sorted(df.history_length.unique())
    plt.rcParams.update({"font.size": FONT, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.titlesize": FONT,
                         "legend.frameon": False, "legend.fontsize": FONT - 1})
    fig = plt.figure(figsize=FIGSIZE)
    top = fig.add_gridspec(1, 2, left=0.11, right=0.985, top=0.88, bottom=0.6, width_ratios=[2.4, 1.0], wspace=0.15)
    bot = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.38, bottom=0.10, width_ratios=[1.1, 1, 1.3], wspace=0.45)
    ax_a, ax_m = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    ax_b, ax_c, ax_d = (fig.add_subplot(bot[i]) for i in range(3))

    # ---- reference trajectory and turn intervals (first test seed) ----------
    d = df[df.history_length == L_REF]
    ref = d[(d.method == "Proposed") & (d.seed == d.seed.min())]
    xy_ref = np.array(ref.x.tolist())[:, :2]
    turns = turn_mask(route, xy_ref)
    t_ref = ref.t.to_numpy() * dt

    # (a) first-input error relative to Full: median and IQR over test seeds
    for k, (a, b) in enumerate(intervals(turns)):
        ax_a.axvspan(t_ref[a], t_ref[min(b, len(t_ref) - 1)], color=TURN_SHADE, lw=0, zorder=0)
        ax_a.text(0.5 * (t_ref[a] + t_ref[min(b, len(t_ref) - 1)]), 30, f"turn {k + 1}",
                  ha="center", va="center", fontsize=FONT - 1.0, color="0.45")
    for method in ONLINE:
        e = (d[d.method == method].pivot_table(index="t", columns="seed", values="input_error")
             .clip(lower=ERROR_FLOOR))
        time = e.index.to_numpy() * dt
        ax_a.fill_between(time, e.quantile(0.25, axis=1), e.quantile(0.75, axis=1),
                          color=COLORS[method], alpha=0.22, lw=0)
        ax_a.plot(time, e.median(axis=1), color=COLORS[method], lw=1.0, label=LABELS[method])
    ax_a.axhline(1.0, color="0.4", lw=0.7, ls=":")
    ax_a.text(55.5, 1.4, r"$1$", fontsize=FONT - 0.5, color="0.3", va="bottom")
    ax_a.text(0.5, 1.4 * ERROR_FLOOR, r"$\leq 10^{-3}$: identical to Full", fontsize=FONT - 1.5,
              color=COLORS["Proposed"], va="bottom")
    ax_a.set_yscale("log")
    ax_a.set_ylim(ERROR_FLOOR-0.001, 80)
    ax_a.set_xlim(0, time[-1])
    ax_a.set_xlabel("time [s]")
    ax_a.set_ylabel("Normalized input error\n" + r"$\|u_t-u_t^{\rm F}\|/\delta_u$")
    handles, labels = ax_a.get_legend_handles_labels()
    handles += [Patch(facecolor=TURN_SHADE, lw=0)]
    labels += ["narrow turn"]
    ax_a.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=5,
                handlelength=1.3, columnspacing=1.0, borderaxespad=0.1)
    ax_a.set_title("(a) First-input error relative to Full", loc="left", pad=16)

    # route map with the two narrow turns
    normals = np.column_stack((-np.sin(route.headings), np.cos(route.headings)))
    for sign in (1, -1):
        edge = route.points + sign * route.half_widths[:, None] * normals
        ax_m.plot(*edge.T, color="0.55", lw=0.6)
    narrow = route.half_widths <= route.half_widths.min() + 1e-9
    for k, (a, b) in enumerate(intervals(narrow)):
        seg = route.points[a:b]
        ax_m.plot(*seg.T, color="0.85", lw=6, solid_capstyle="butt", zorder=0)
        ax_m.text(*seg[len(seg) // 2] + np.array([2.5, -2.5]), f"turn {k + 1}", fontsize=FONT - 1.0, color="0.45")
    ax_m.plot(*xy_ref.T, color=COLORS["Proposed"], lw=0.9)
    ax_m.plot(*xy_ref[0], marker="o", ms=3, color="k")
    ax_m.text(*xy_ref[0] + np.array([-1.0, 2.5]), "start", fontsize=FONT - 1.5)
    ax_m.set_aspect("equal")
    ax_m.set_xlabel("$x$ [m]")
    ax_m.set_ylabel("$y$ [m]")
    ax_m.set_title("Route", loc="left", pad=16)

    # (b) blocks loaded per step
    for method in METHODS:
        loaded = [df[(df.method == method) & (df.history_length == L)].loaded.median() for L in lengths]
        hollow = method == "Arrival"  # Arrival and Recent-k load the same window
        ax_b.plot(lengths, loaded, color=COLORS[method], marker=MARKERS[method], ms=2 if hollow else 1.6,
                  lw=1.0, ls="--" if hollow else "-", mfc="white" if hollow else COLORS[method],
                  label=LABELS[method], zorder=3 if hollow else 2)
    log_axis_lengths(ax_b, lengths)
    ax_b.set_yscale("log")
    ax_b.set_ylim(4, 4e4)
    ax_b.set_ylabel("loaded blocks per step")
    ax_b.legend(fontsize=FONT - 1.2, loc="upper left", ncol=2, handlelength=1.6, columnspacing=0.8)
    ax_b.set_title("(b) Retrieved history", loc="left")

    # (c) P95 step time with the deadline
    for method in METHODS:
        p95 = [df[(df.method == method) & (df.history_length == L)].total_ms.quantile(0.95) for L in lengths]
        ax_c.plot(lengths, p95, color=COLORS[method], marker=MARKERS[method], ms=2, lw=1.0)
    ax_c.axhline(deadline, color="#c0392b", lw=0.8, ls="--")
    ax_c.text(lengths[0] / 1.3, deadline * 1.18, r"deadline $T^{\max}$", fontsize=FONT - 1.5, color="#c0392b")
    log_axis_lengths(ax_c, lengths)
    ax_c.set_yscale("log")
    ax_c.set_ylim(5, deadline * 1.7)
    ax_c.set_ylabel("P95 step time [ms]")
    ax_c.set_title("(c) Step latency", loc="left")

    # (d) median step-time breakdown at L_REF, all methods (broken time axis for Full)
    dref = df[df.history_length == L_REF].copy()
    cols = [c for c, _, _ in PARTS[:-1]]
    for c in cols:
        if c not in dref:
            dref[c] = 0.0
    dref[cols] = dref[cols].fillna(0.0)
    dref["other_ms"] = (dref.total_ms - dref[cols].sum(axis=1)).clip(lower=0)
    ax_d.remove()
    sub = bot[2].subgridspec(1, 2, width_ratios=[2.2, 1.0], wspace=0.02)
    ax_d, ax_e = fig.add_subplot(sub[0]), fig.add_subplot(sub[1], sharey=None)
    y = np.arange(len(METHODS))[::-1]
    totals = np.zeros(len(METHODS))
    for col, label, color in PARTS:
        values = np.array([dref[dref.method == m][col].median() for m in METHODS])
        for ax in (ax_d, ax_e):
            ax.barh(y, values, left=totals, color=color, height=0.5, label=label, lw=0)
        totals += values
    BREAK = (20.0, max(totals) - 12.0, max(totals) * 1.04)
    ax_d.set_xlim(0, BREAK[0])
    ax_e.set_xlim(BREAK[1], BREAK[2])
    for ax in (ax_d, ax_e):
        ax.set_ylim(-0.5, len(METHODS) + 1.3)
    ax_d.set_yticks(y, [LABELS[m] for m in METHODS])
    ax_d.tick_params(axis="y", length=0)
    ax_d.spines["left"].set_visible(False)
    ax_e.set_yticks([])
    ax_e.spines["left"].set_visible(False)
    ax_e.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax_d.set_xticks([0, 5, 10, 15])
    for ax, x0 in ((ax_d, 1.0), (ax_e, 0.0)):  # break marks
        kw = dict(transform=ax.transAxes, color="0.3", lw=0.6, clip_on=False)
        ax.plot([x0 - 0.03 * (1 if ax is ax_e else 0.45), x0 + 0.03 * (1 if ax is ax_e else 0.45)], [-0.03, 0.03], **kw)
    for yi, m, tot in zip(y, METHODS, totals):
        ax = ax_e if tot > BREAK[0] else ax_d
        ax.text(tot + (0.4 if ax is ax_d else 0.5), yi, f"{tot:.0f}", va="center", fontsize=FONT - 2, color="0.3")
    ax_d.set_xlabel("median step time [ms]", x=0.68)
    ax_e.set_zorder(0)
    ax_d.set_zorder(1)
    ax_d.legend(loc="upper left", ncol=3, handlelength=0.8, columnspacing=0.5, handletextpad=0.3,
                fontsize=FONT - 2, borderaxespad=0.1, bbox_to_anchor=(0.0, 1.02)).set_zorder(10)
    ax_d.set_title(f"(d) Time per step, $L_t={L_REF}$", loc="left")

    for ax in (ax_a, ax_b, ax_c):
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    for axis in (ax_a, ax_b, ax_c, ax_d, ax_e, ax_m):
        axis.tick_params(labelsize=6.2)

    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(out / "new"/ f"fig3_asv.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / 'fig3_asv.png'}")


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "stage5_asv_test"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else run
    plot(run, out)
    # if out == run:
    #     target = ROOT / "Paper" / "generated"
    #     shutil.copy(run / "fig3_asv.pdf", target / "fig3_asv.pdf")
