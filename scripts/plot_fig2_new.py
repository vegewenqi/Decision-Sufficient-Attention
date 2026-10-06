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
from matplotlib.ticker import FixedLocator, LogLocator, MaxNLocator, NullLocator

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
    
    # 论文全局绘图参数设置
    plt.rcParams.update({
        "font.size": 8, 
        "axes.spines.top": False, 
        "axes.spines.right": False,
        "axes.linewidth": 0.6, 
        "xtick.major.width": 0.6, 
        "ytick.major.width": 0.6,
        "font.family": "serif", 
        "mathtext.fontset": "cm"
    })
    
    # 微调高度比例，给多排 legend 留出一点呼吸空间
    fig = plt.figure(figsize=(3.5, 4.9), constrained_layout=True)
    grid = fig.add_gridspec(3, 1, height_ratios=[1.7, 1.0, 1.0])
    
    ax_a = fig.add_subplot(grid[0])
    methods = ["Proposed", "Est-k", "Recent-k"]
    
    n_max = steps[-1]["count"]
    idx_d = np.flatnonzero(labels == 0)
    idx_s = np.flatnonzero(labels == 1)
    n_d = idx_d.size  
    n_s = idx_s.size  
    n_info = n_d + n_s

    # --- 1. 阻尼带压缩系数 ---
    d_scale = 0.5
    d_height = n_d * d_scale
    s_height = n_s
    tail_height = 18.0

    def y_of(index):
        index = np.asarray(index, dtype=float)
        y_d = index * d_scale
        y_s = d_height + (index - n_d)
        y_tail = d_height + s_height + tail_height * (index - n_info) / (n_max - n_info)
        return np.where(index < n_d, y_d, np.where(index < n_info, y_s, y_tail))

    lane = d_height + s_height + tail_height + 15
    
    for lane_index, method in enumerate(methods):
        offset = (len(methods) - 1 - lane_index) * lane
        
        # 背景色块 (加入 edgecolor="none" 防止在某些 PDF 阅读器中出现细微白边)
        ax_a.axhspan(offset, offset + d_height, color="#e9e4f5", lw=0, edgecolor="none", zorder=0)
        ax_a.axhspan(offset + d_height, offset + d_height + s_height, color="#fbe7d6", lw=0, edgecolor="none", zorder=0)
        ax_a.axhspan(offset + d_height + s_height, offset + d_height + s_height + tail_height, color="#f2f2f0", lw=0, edgecolor="none", zorder=0)

        for s, time in zip(steps, t):
            support = np.asarray(s[f"support_{method}"])
            # 微调散点大小和透明度，让密集区域更有层次
            ax_a.scatter(np.full(support.size, time), offset + y_of(support), 
                         s=2.0, marker="s", color=COLORS[method], linewidths=0, alpha=0.9, zorder=2)
            
        ax_a.text(t[-1] + 0.2, offset + (d_height + s_height + tail_height) / 2, LABELS[method], 
                  va="center", ha="left", fontsize=6.5, color="0.15")

    # --- 2. 融合版：隐藏刻度和边框，将关键索引写入 Y 轴名称 ---
    ax_a.spines["left"].set_visible(False)  # 隐藏左侧实线
    ax_a.set_yticks([])                     # 完全隐藏刻度数字和短线
    
    ax_a.set_ylabel("Factor Index $j$ \n(boundaries: 0, 50, 65, 239)", fontsize=6.5, labelpad=4)
    ax_a.set_xlim(t[0] - 0.1, t[-1] + 1.5)
    ax_a.set_ylim(0, len(methods) * lane - 6)
    plt.setp(ax_a.get_xticklabels(), visible=False)

    # 修复图例把柄 (handles)，确保框线一致
    handles = [plt.Rectangle((0, 0), 1, 1, color=shade, lw=0) for _, shade in BLOCKS]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#f2f2f0", lw=0))
    ax_a.legend(handles, ["damping block", "stiffness block", "weak/recent"],
                loc="upper left", fontsize=6.5, frameon=False, ncol=3, 
                bbox_to_anchor=(0.04, 1.12), handlelength=1.2, columnspacing=1.0)
    ax_a.set_title("(a)", loc="center", fontsize=6.5, pad=13)

    # --- Panel (b) ---
    ax_b = fig.add_subplot(grid[1], sharex=ax_a)
    bound = np.array([s["E"] for s in steps])
    actual = np.array([s.get("e_psi_actual", np.nan) for s in steps])
    threshold = 1.0 - config["attention"]["beta"]
    
    ax_b.semilogy(t, bound, color=COLORS["Proposed"], lw=1.2, label=r"Bound $\bar E_t$")
    ax_b.semilogy(t, np.maximum(actual, 1e-6), color="0.25", lw=1.0, ls="--", label=r"Actual $e_{\Psi,t}^{\rm act}$")
    ax_b.axhline(threshold, color="#B33B35", lw=1.0, ls=":", zorder=1)
    ax_b.annotate(r"$1-\beta_t$", xy=(0.98, threshold),
                  xycoords=("axes fraction", "data"), xytext=(0, -11),
                  textcoords="offset points", ha="right", va="bottom", color="#9C2F2A", fontsize=6.5)
    
    ax_b.set_ylabel("Normalized\nsignature error", fontsize=6.5)
    ax_b.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=3)
    ax_b.set_ylim(1e-4, 3)
    ax_b.set_title("(b)", loc="center", fontsize=6.5)
    plt.setp(ax_b.get_xticklabels(), visible=False)

    # --- Panel (c) ---
    ax_c = fig.add_subplot(grid[2], sharex=ax_a)
    for method in methods:
        err = np.maximum([s[f"err_{method}"] for s in steps], 1e-4)
        ax_c.semilogy(t, err, color=COLORS[method], lw=1.0, marker=MARKERS[method], ms=1.5,  # 稍微增大marker
                      markevery=3, label=LABELS[method])
        
    ax_c.axhline(1, color="0.45", lw=0.75, ls=":", zorder=1)
    ax_c.annotate(r"$1$", xy=(0.98, 1), xycoords=("axes fraction", "data"),
                  xytext=(0, -2), textcoords="offset points", ha="right", va="top", color="0.35", fontsize=6.5)
    ax_c.set_ylabel("Normalized input error\n" + r"$|u_t-u_t^{\mathrm{F}}|/\delta_{u,t}$",
                    labelpad=4, linespacing=1.2, fontsize=6.5)
    ax_c.set_xlabel("Time [s]", fontsize=6.5)
    ax_c.set_ylim(1e-6, 300)
    ax_c.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=3)
    ax_c.set_title("(c)", loc="center", fontsize=6.5)

    # --- 全局格式化与对齐 ---
    for axis in (ax_a, ax_b, ax_c):
        axis.tick_params(labelsize=6.2)
        
    for axis in (ax_b, ax_c):
        axis.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
        axis.yaxis.set_minor_locator(NullLocator())
        # 为对数坐标系添加极细微的水平网格线，增强可读性
        axis.grid(True, which="major", axis="y", ls="--", lw=0.4, alpha=0.2, color="gray")

    # 【核心微调】：强制对齐三个子图的 Y 轴 label，保证论文版面整洁
    fig.align_ylabels([ax_a, ax_b, ax_c])

    out_dir = run / "new"
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(out_dir / f"fig2_convex.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=ROOT / "results" / "stage5_convex_test",
                        help="result directory (default: the final paper run)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--context", default="setpoint")
    args = parser.parse_args()
    plot_fig2(args.run, args.seed, args.context)