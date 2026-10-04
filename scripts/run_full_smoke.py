"""Run the stage-one Full estimator/MPC demo from a saved configuration."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

from dsa.evaluation.full_loop import run_full_loop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "convex_smoke.json")
    parser.add_argument("--output", type=Path, help="New run directory; existing runs are never overwritten")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--loss", choices=("quartic", "pseudo_huber"))
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.seed is not None:
        config["seed"] = args.seed
    if args.steps is not None:
        config["steps"] = args.steps
    if args.loss is not None:
        config["estimator"]["loss"] = args.loss
    stamp = datetime.now(ZoneInfo("Asia/Dubai")).strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or ROOT / "results" / f"stage1_{stamp}_seed{config['seed']}"
    summary = run_full_loop(config, output.resolve(), ROOT, plot=not args.no_plot)
    print(json.dumps(summary, indent=2))
    print(f"Saved run: {output.resolve()}")
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
