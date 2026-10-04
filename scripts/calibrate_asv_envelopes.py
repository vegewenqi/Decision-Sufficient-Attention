"""Sample-validated derivative envelopes for the ASV certificate (development seeds only).

Along Full closed loops, at every `stride`-th step the branch Jacobian rows
D_eta Psi_r are re-evaluated at whitened perturbations ||zeta||_2 in
{rho/2, rho}. When the active set is unchanged, the per-row ratio
||D Psi_r(zeta) - D Psi_r(0)|| / ||zeta|| is recorded. The envelope is the
maximum over samples (exact key, and stage-free group), inflated online by
`inflation`. Samples where the active set changes are counted, not used.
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
from scipy import linalg

from dsa.attention.asv_geometry import envelope_group
from dsa.control.asv_mpc import reference_window
from dsa.evaluation.asv_methods import Rollout
from dsa.models.asv import regression_block, step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "asv.json")
    parser.add_argument("--history-length", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--directions", type=int, default=6)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    cal = config["calibration"]
    rho = cal["rho_validated"]
    exact, group = {}, {}
    used = changed = unsupported = 0
    rng = np.random.default_rng(2024)
    warnings.simplefilter("ignore")
    for seed in config["seeds"]["development"]:
        for L in [args.history_length]:
            roll = Rollout(config, seed, L, "Full", None)
            whiten_t = linalg.solve_triangular(np.linalg.cholesky(roll.metric), np.eye(5), lower=True).T
            par = roll.par
            x = np.array([*config["route"]["start"], config["route"]["heading"], config["route"]["speed"], 0, 0])
            measured, s_guess = roll.observe(x), 0.0
            bound = np.asarray(config["plant"]["disturbance_bound"], float)
            for t in range(config["eval_steps"]):
                ref, chan, s_now = reference_window(roll.route, measured[:2], measured[2], s_guess,
                                                    config["route"]["speed"], roll.mpc.N, par.dt)
                result = roll.decide(measured, ref, chan)
                if t % args.stride == 0 and result.solution is not None:
                    base = roll.kkt.linearize(result.solution)
                    if base.supported:
                        D0 = base.dpsi_deta @ whiten_t
                        warm = (result.solution.z, result.solution.lam_g, result.solution.lam_x)
                        for _ in range(args.directions):
                            direction = rng.normal(size=5)
                            direction /= np.linalg.norm(direction)
                            for radius in (0.5 * rho, rho):
                                eta = result.eta + whiten_t @ (radius * direction)
                                sol = roll.offline_mpc.solve(measured, eta, ref, chan, warm=warm)
                                lin = roll.kkt.linearize(sol) if sol.success else None
                                if lin is None or not lin.supported:
                                    unsupported += 1
                                    continue
                                if lin.active_keys != base.active_keys or lin.row_keys != base.row_keys:
                                    changed += 1
                                    continue
                                used += 1
                                ratios = np.linalg.norm(lin.dpsi_deta @ whiten_t - D0, axis=1) / radius
                                for key, value in zip(base.row_keys, ratios):
                                    exact[key] = max(exact.get(key, 0.0), float(value))
                                    g = envelope_group(key)
                                    group[g] = max(group.get(g, 0.0), float(value))
                w = np.clip(np.asarray(config["plant"]["disturbance_std"]) * roll.rng_plant.normal(size=3), -bound, bound)
                x_next = step(x, result.u, roll.eta_true, par, disturbance=w)
                m_next = roll.record(result.u, x_next)
                x, measured, s_guess = x_next, m_next, s_now
                if s_now > roll.route.length - 2.0:
                    break
            print(f"seed {seed} L {L}: used {used}, active-set changes {changed}, unsupported {unsupported}", flush=True)
    data = {"rho_validated": rho, "inflation": cal["inflation"], "samples_used": used,
            "active_set_changes": changed, "unsupported": unsupported,
            "exact": [[list(k), v] for k, v in exact.items()],
            "group": [[list(k), v] for k, v in group.items()]}
    args.output = args.output or ROOT / "configs" / f"asv_envelopes_L{args.history_length}.json"
    args.output.write_text(json.dumps(data, indent=0), encoding="utf-8")
    print(f"saved {args.output} with {len(exact)} row keys, {len(group)} groups")


if __name__ == "__main__":
    main()
