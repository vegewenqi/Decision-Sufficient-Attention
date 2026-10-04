"""Shared-KKT MPC-RL diagnostic (paper Table II).

At accepted (certified) ASV Proposed solutions, compute the policy Jacobian
J_theta = -P_u F_omega^{-1} F_theta by (i) back-substitution with the
factorization formed for the attention geometry and (ii) a fresh
factorization of the same matrix. Timings are medians of repeated calls.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import warnings

ROOT = Path(__file__).resolve().parents[1]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

from dsa.attention.asv_geometry import Envelopes
from dsa.control.asv_kkt import policy_jacobian
from dsa.control.asv_mpc import reference_window
from dsa.evaluation.asv_methods import Rollout
from dsa.evaluation.convex_benchmark import save
from dsa.models.asv import step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "asv.json")
    parser.add_argument("--history-length", type=int, default=800)
    parser.add_argument("--points", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "stage5_kkt_reuse")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    env = Envelopes.from_json(json.loads((ROOT / "configs" / f"asv_envelopes_L{args.history_length}.json").read_text()))
    warnings.simplefilter("ignore")
    records = []
    for seed in config["seeds"]["test"]:
        roll = Rollout(config, seed, args.history_length, "Proposed", env)
        par = roll.par
        x = np.array([*config["route"]["start"], config["route"]["heading"], config["route"]["speed"], 0, 0])
        measured, s_guess = roll.observe(x), 0.0
        bound = np.asarray(config["plant"]["disturbance_bound"], float)
        stride = max(config["eval_steps"] // (args.points // len(config["seeds"]["test"]) + 1), 1)
        for t in range(config["eval_steps"]):
            ref, chan, s_now = reference_window(roll.route, measured[:2], measured[2], s_guess,
                                                config["route"]["speed"], roll.mpc.N, par.dt)
            result = roll.decide(measured, ref, chan)
            if t % stride == 0 and result.certified and len(records) < args.points:
                lin = result.geometry.linearization
                reuse_t, fresh_t = [], []
                for _ in range(args.repeats):
                    J_reuse, ms = policy_jacobian(lin, fresh=False)
                    reuse_t.append(ms)
                    J_fresh, ms = policy_jacobian(lin, fresh=True)
                    fresh_t.append(ms)
                rel = float(np.linalg.norm(J_reuse - J_fresh) / (np.linalg.norm(J_fresh) + 1e-12))
                records.append({"seed": seed, "t": t, "reuse_ms": float(np.median(reuse_t)),
                                "fresh_ms": float(np.median(fresh_t)), "rel_error": rel,
                                "kkt_size": int(lin.kkt_matrix.shape[0])})
            w = np.clip(np.asarray(config["plant"]["disturbance_std"]) * roll.rng_plant.normal(size=3), -bound, bound)
            x_next = step(x, result.u, roll.eta_true, par, disturbance=w)
            m_next = roll.record(result.u, x_next)
            x, measured, s_guess = x_next, m_next, s_now
            if s_now > roll.route.length - 2.0:
                break
        print(f"seed {seed}: {len(records)} points", flush=True)
        if len(records) >= args.points:
            break
    reuse = np.array([r["reuse_ms"] for r in records])
    fresh = np.array([r["fresh_ms"] for r in records])
    rel = np.array([r["rel_error"] for r in records])
    summary = {"points": len(records), "history_length": args.history_length,
               "reuse_ms_median": float(np.median(reuse)), "fresh_ms_median": float(np.median(fresh)),
               "fresh_over_reuse_median": float(np.median(fresh / reuse)),
               "rel_error_median": float(np.median(rel)), "rel_error_max": float(np.max(rel)),
               "kkt_size_median": float(np.median([r["kkt_size"] for r in records])),
               "note": "F_theta is assembled with the attention linearization; both timings exclude it equally."}
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "points.json", records)
    save(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
