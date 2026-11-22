"""Convex benchmark (Sec. VII-A, Fig. 2): Proposed vs Recent-k vs Est-k, certificate audit.

Writes config.json, manifest.json, episodes.json, summary.json and steps.csv
into a new run directory, then draws the Fig. 2 draft.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

ROOT = Path(__file__).resolve().parents[1]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import pandas as pd

from dsa.evaluation.convex_benchmark import run_episode, save, summarize
from dsa.evaluation.full_loop import runtime_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "convex_benchmark.json")
    parser.add_argument("--seeds", default="test", help="'test', 'development', or comma-separated ints")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    seeds = (config["seeds"][args.seeds] if args.seeds in config["seeds"]
             else [int(s) for s in args.seeds.split(",")])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (args.output or ROOT / "results" / f"convex_benchmark_{args.seeds}_{stamp}").resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.mkdir(parents=True)
    save(output / "config.json", config)
    manifest = runtime_metadata(config, ROOT)
    manifest.update(scope="Stage 2 convex benchmark: offline matched-budget retrieval diagnostic "
                          "and posterior certificate audit", seeds=seeds, status="running")
    save(output / "manifest.json", manifest)
    started = perf_counter()
    episodes = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # divergent trial radii are rejected
        for seed in seeds:
            for context in config["contexts"]:
                episodes.append(run_episode(config, seed, context, keep_supports=True))
                print(f"seed {seed} {context['name']}: done", flush=True)
    summary = summarize(episodes)
    summary["by_context"] = {
        context["name"]: summarize([e for e in episodes if e["context"] == context["name"]])
        for context in config["contexts"]
    }
    summary["seeds"] = seeds
    save(output / "episodes.json", episodes)
    save(output / "summary.json", summary)
    flat = [{k: v for k, v in row.items() if not k.startswith("support_") and k not in ("checks",)}
            for episode in episodes for row in episode["steps"]]
    pd.DataFrame(flat).to_csv(output / "steps.csv", index=False)
    manifest.update(status="completed", wall_time_s=perf_counter() - started,
                    completed_utc=datetime.now(timezone.utc).isoformat())
    save(output / "manifest.json", manifest)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_context"}, indent=1))
    if not args.no_plot:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from plot_fig2 import plot_fig2
        plot_fig2(output)
    print(f"Saved run: {output}")


if __name__ == "__main__":
    main()
