"""Convex benchmark (paper Sec. VII-A): retrieval, certification, offline audit.

Per (seed, context) episode the plant is driven by the released Proposed
action. At every step, offline and at the same (x_t, record):
  * Full: all available factors;
  * Recent-k and Est-k: Proposed's realized budget k_t (mandatory included);
  * audit of certified decisions against the same-branch full continuation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dsa.attention.geometry import continuation_signature
from dsa.attention.selection import certify_expand, predictive_geometry, top
from dsa.estimation import HistoryCache, solve_estimate
from dsa.models.convex_benchmark import (
    estimator_parts, generate_record, make_controller, system_matrices,
)


def _estimate(factors, prior, indices, warm, est):
    result = solve_estimate(factors, prior, initial=warm, indices=indices,
                            tolerance=est["tolerance"], max_iterations=est["max_iterations"])
    if not result.converged:
        raise RuntimeError("estimator did not converge")
    return result


def audit_decision(decision, full_eta, mpc, cache, beta, delta_u, offline_mpc, tol):
    """Check estimator/signature/input bounds and active-set preservation."""
    cert, geo = decision.certificate, decision.geometry
    e_eta = float(cache.norm(full_eta - decision.eta))
    psi_hat = geo.signature
    psi_full, _ = continuation_signature(mpc, decision.solution, geo, full_eta)
    e_psi = float(np.linalg.norm(geo.weights * (psi_full - psi_hat)))
    n_u = geo.n_inputs
    barrier_ok = True
    for s in np.linspace(0.0, 1.0, 11):
        psi_s, _ = continuation_signature(mpc, decision.solution, geo, decision.eta + s * (full_eta - decision.eta))
        if np.any(psi_s[n_u:] <= beta * geo.margins - tol):
            barrier_ok = False
    # Independent QP solve at the full estimate: same active set and input?
    full_solution = offline_mpc.solve(decision.solution.initial_state, full_eta, decision.solution.reference)
    offline_geo = offline_mpc.linearize(full_solution)
    active_full = tuple((b.kind, b.stage, b.component, b.side) for b in offline_geo.active_set)
    u_err = float(np.linalg.norm(psi_full[:n_u] - psi_hat[:n_u]))
    checks = {
        "estimator_bound": e_eta <= cert.e_eta + tol,
        "signature_bound": e_psi <= cert.E + tol,
        "input_bound": u_err < (1.0 - beta) * delta_u + tol,
        "barriers_along_segment": barrier_ok,
        "active_set_preserved": active_full == geo.active_keys,
        "continuation_matches_qp": float(np.linalg.norm(full_solution.inputs[0] - psi_full[:n_u])) <= 1e-5,
    }
    return {"e_eta_actual": e_eta, "e_psi_actual": e_psi, "checks": checks,
            "discrepancy": not all(checks.values())}


def reference_at(context: dict, t: int) -> np.ndarray:
    value = np.zeros(len(context["x0"]))
    for start, state in context.get("reference", []):
        if t >= start:
            value = np.asarray(state, dtype=float)
    return value


def run_episode(config: dict, seed: int, context: dict, keep_supports: bool = False) -> dict:
    est, att = config["estimator"], config["attention"]
    design, targets, labels = generate_record(config, seed)
    L0 = int(sum(block["count"] for block in config["history"]["blocks"]))
    factors, prior = estimator_parts(config, design, targets)
    metric = prior.precision + np.einsum(
        "lm,lmp,lmq->pq", factors.weights[:L0], factors.A[:L0], factors.A[:L0])
    cache = HistoryCache(factors, prior, metric)
    full0 = _estimate(factors, prior, np.arange(L0), prior.mean, est)
    cache.store(np.arange(L0), full0.eta)  # amortized preprocessing of the initial record
    mpc, offline_mpc, audit_mpc = make_controller(config), make_controller(config), make_controller(config)
    A0, directions, B = system_matrices(config["model"])
    eta_true = np.asarray(config["model"]["eta_true"], dtype=float)
    A_true = A0 + np.einsum("p,pij->ij", eta_true, directions)
    rng = np.random.default_rng(10_000 + seed)
    x = np.asarray(context["x0"], dtype=float)
    released, full_warm = full0.eta.copy(), full0.eta.copy()
    steps = []
    for t in range(config["steps"]):
        count = L0 + t
        if t > 0:
            cache.store([count - 1], released)  # newest factor cached on arrival
        ref = reference_at(context, t)
        key_anchor = released if att.get("key_anchor", "prior") == "lagged" else prior.mean
        predictive = predictive_geometry(cache, count, key_anchor, mpc, x, released, att["delta_u"], ref)
        decision = certify_expand(factors, prior, cache, count, mpc, x, predictive, released, att, est, ref)
        k = decision.support.size
        full = _estimate(factors, prior, np.arange(count), full_warm, est)
        full_warm = full.eta
        u_full = offline_mpc.solve(x, full.eta, ref).inputs[0]
        mandatory = np.arange(count - att["mandatory"], count)
        excluded = np.zeros(count, dtype=bool)
        excluded[mandatory] = True
        supports = {
            "Proposed": decision.support,
            "Recent-k": np.arange(count - k, count),
            "Est-k": np.sort(np.concatenate((mandatory, top(predictive.estimation_scores(), excluded, k - mandatory.size)))),
        }
        record = {"seed": seed, "context": context["name"], "t": t, "count": count, "k": int(k),
                  "x": x.tolist(), "ref": ref.tolist(), "certified": bool(decision.certified), "rank": decision.rank,
                  "rounds": len(decision.rounds), "u_full": u_full.tolist(),
                  "query_valid": bool(predictive.geometry.valid),
                  "query_v1": predictive.geometry.Vt[0].tolist() if predictive.geometry.valid else None,
                  "query_sigma": predictive.geometry.singular_values.tolist() if predictive.geometry.valid else None,
                  "eta_full": full.eta.tolist(), "eta_proposed": decision.eta.tolist()}
        for name, support in supports.items():
            if name == "Proposed":
                u = decision.input
            else:
                eta_m = _estimate(factors, prior, support, released, est).eta
                u = offline_mpc.solve(x, eta_m, ref).inputs[0]
            record[f"err_{name}"] = float(np.linalg.norm(u - u_full) / att["delta_u"])
            record[f"blocks_{name}"] = np.bincount(labels[support], minlength=labels.max() + 1).tolist()
            if keep_supports:
                record[f"support_{name}"] = support.tolist()
        cert = decision.certificate
        record.update({"E": cert.E, "e_eta_bound": cert.e_eta, "R": cert.R, "reason": cert.reason,
                       "terms": list(cert.terms), "threshold": 1.0 - att["beta"]})
        if decision.certified:
            record.update(audit_decision(decision, full.eta, mpc, cache, att["beta"], att["delta_u"],
                                         audit_mpc, config["audit_tolerance"]))
        steps.append(record)
        w = config["model"]["disturbance_bound"] * rng.uniform(-1, 1, size=x.size)
        x = A_true @ x + B @ decision.input + w
        released = decision.eta.copy()
    return {"seed": seed, "context": context["name"], "labels": labels.tolist(), "L0": L0, "steps": steps}


def summarize(episodes: list[dict]) -> dict:
    rows = [row for episode in episodes for row in episode["steps"]]
    out = {"decisions": len(rows)}
    for name in ("Proposed", "Recent-k", "Est-k"):
        errors = np.array([row[f"err_{name}"] for row in rows])
        out[f"p95_err_{name}"] = float(np.quantile(errors, 0.95))
        out[f"median_err_{name}"] = float(np.median(errors))
        out[f"frac_err_gt1_{name}"] = float(np.mean(errors > 1.0))
    fractions = np.array([row["k"] / row["count"] for row in rows])
    out["median_retained_fraction"] = float(np.median(fractions))
    out["mean_retained_fraction"] = float(np.mean(fractions))
    certified = [row for row in rows if row["certified"]]
    out["certified_fraction"] = len(certified) / len(rows)
    out["full_fallback_fraction"] = float(np.mean([row["k"] == row["count"] for row in rows]))
    if certified:
        ratio = np.array([row["E"] / max(row["e_psi_actual"], 1e-15) for row in certified])
        out["bound_over_actual_median"] = float(np.median(ratio))
        out["bound_over_actual_p10_p90"] = [float(np.quantile(ratio, 0.1)), float(np.quantile(ratio, 0.9))]
        out["audited"] = len(certified)
        out["audit_discrepancies"] = int(sum(row["discrepancy"] for row in certified))
        failed = {}
        for row in certified:
            for key, ok in row["checks"].items():
                failed[key] = failed.get(key, 0) + (not ok)
        out["audit_failures_by_check"] = failed
    return out


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")
