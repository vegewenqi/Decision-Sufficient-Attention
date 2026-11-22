"""ASV case study (Sec. VII-B, Fig. 3, Table I): Full, Arrival, Recent-k, Proposed on the ASV route (paired seeds).

Runs serially (timing), writes rows.csv, summary.json (Table I quantities per
history length) and a Fig. 3 draft. Envelopes: configs/asv_envelopes_L{L}.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
import pandas as pd

from dsa.attention.asv_geometry import Envelopes
from dsa.evaluation.asv_methods import METHODS, run_rollout
from dsa.evaluation.convex_benchmark import save
from dsa.evaluation.full_loop import runtime_metadata


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for L, dL in df.groupby("history_length"):
        full_cost = dL[dL.method == "Full"].groupby("seed").stage_cost.sum()
        table = {}
        for method, d in dL.groupby("method"):
            cost = d.groupby("seed").stage_cost.sum()
            ratio = (cost / full_cost.reindex(cost.index)).dropna()
            reduced = d[d.loaded < d["count"]] if method == "Proposed" else d
            entry = {
                "loaded_pct_median": float(100 * np.median(d.loaded / d["count"])),
                "input_error_p95": float(d.input_error.quantile(0.95)),
                "time_ms_p95": float(d.total_ms.quantile(0.95)),
                "time_ms_median": float(d.total_ms.median()),
                "cost_ratio_mean": float(ratio.mean()), "cost_ratio_std": float(ratio.std(ddof=1)) if len(ratio) > 1 else 0.0,
                "backup_pct": float(100 * d.backup.mean()),
                "deadline_miss_pct": float(100 * d.deadline_miss.mean()),
                "channel_violations": int((d.lateral_ratio > 1).sum()),
                "steps": int(len(d)), "seeds": int(d.seed.nunique()),
            }
            if method == "Proposed":
                entry["certified_release_pct"] = float(100 * d.certified.mean())
                entry["reduced_certified_pct"] = float(100 * (d.certified & (d.loaded < d["count"])).mean())
                audited = d[d.certified & (d.loaded < d["count"])]
                entry["audited"] = int(len(audited))
                entry["audit_discrepancies"] = int(audited.get("discrepancy", pd.Series(dtype=bool)).fillna(False).sum())
                if "e_psi_actual" in audited and len(audited):
                    entry["bound_over_actual_median"] = float(np.nanmedian(audited.E / audited.e_psi_actual.clip(lower=1e-12)))
                del reduced
            table[method] = entry
        out[str(L)] = table
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "asv.json")
    parser.add_argument("--seeds", default="development")
    parser.add_argument("--lengths", default=None, help="comma-separated history lengths")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    seeds = config["seeds"][args.seeds] if args.seeds in config["seeds"] else [int(s) for s in args.seeds.split(",")]
    lengths = [int(v) for v in args.lengths.split(",")] if args.lengths else config["history_lengths"]
    methods = args.methods.split(",")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = (args.output or ROOT / "results" / f"asv_compare_{args.seeds}_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    save(output / "config.json", config)
    manifest = runtime_metadata(config, ROOT)
    manifest.update(scope="ASV four-method comparison", seeds=seeds, lengths=lengths, methods=methods)
    save(output / "manifest.json", manifest)
    warnings.simplefilter("ignore")
    frames = []
    for L in lengths:
        env = Envelopes.from_json(json.loads((ROOT / "configs" / f"asv_envelopes_L{L}.json").read_text()))
        for seed in seeds:
            for method in methods:
                out = run_rollout(config, seed, L, method, env if method == "Proposed" else None,
                                  steps=args.steps, keep_trace=True)
                d = pd.DataFrame(out["rows"])
                d["method"], d["seed"], d["history_length"] = method, seed, L
                frames.append(d)
                print(f"L={L} seed={seed} {method}: loaded {d.loaded.median():.0f}/{d['count'].median():.0f}, "
                      f"err95 {d.input_error.quantile(.95):.2f}, t50 {d.total_ms.median():.1f} ms", flush=True)
            pd.concat(frames).to_pickle(output / "rows.pkl")
    df = pd.concat(frames, ignore_index=True)
    df.drop(columns=[c for c in ("audit_checks",) if c in df]).to_csv(output / "rows.csv", index=False)
    df.to_pickle(output / "rows.pkl")
    summary = summarize(df)
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=1))
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from plot_fig3 import plot
        plot(output, output)
    except Exception as error:  # plotting is optional for development runs
        print(f"plot skipped: {error}")
    print(f"Saved run: {output}")


if __name__ == "__main__":
    main()
