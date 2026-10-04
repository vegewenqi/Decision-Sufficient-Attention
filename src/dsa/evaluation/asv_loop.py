"""ASV closed loop with the Full-history estimator (stage 3 baseline)."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from dsa.control.asv_mpc import ASVMPC, reference_window
from dsa.estimation import LinearResidualFactors, QuadraticPrior, solve_estimate
from dsa.models.asv import ASVParameters, Route, generate_prehistory, regression_block, step


def make_prior(config):
    prior = config["prior"]
    return QuadraticPrior(np.asarray(prior["mean"], float), np.diag(1.0 / np.asarray(prior["std"], float) ** 2))


def make_route(config):
    route = config["route"]
    return Route(route["segments"], route["start"], route["heading"])


def lateral_error(route: Route, position, s):
    point, heading, width = route.sample(s)
    normal = np.array([-np.sin(heading), np.cos(heading)])
    return float(normal @ (np.asarray(position) - point)), float(width)


def run_full(config: dict, seed: int, history_length: int, steps: int | None = None,
             window: int | None = None) -> dict:
    """``window`` (development only) restricts the estimator to the newest blocks."""
    rng = np.random.default_rng(seed)
    par = ASVParameters.from_config(config["vessel"])
    est = config["estimator"]
    eta_true = np.asarray(config["eta_true"], float)
    pre = generate_prehistory(config, history_length, rng)
    A, a = list(pre["A"]), list(pre["a"])
    prior = make_prior(config)
    route = make_route(config)
    mpc = ASVMPC(config)
    noise = np.asarray(config["prehistory"]["residual_std"], float)
    state_noise = config["prehistory"]["state_noise"]
    x = np.array([*config["route"]["start"], config["route"]["heading"], config["route"]["speed"], 0.0, 0.0])
    measured = x + state_noise * rng.normal(size=x.size)
    eta_hat, s_guess = prior.mean.copy(), 0.0
    log = {k: [] for k in ("x", "u", "eta", "lateral", "width", "solve_ms", "est_ms", "status",
                            "stage_cost", "s", "count")}
    plant = config["plant"]
    for t in range(steps or config["eval_steps"]):
        started = perf_counter()
        lo = 0 if window is None else max(len(A) - window, 0)
        factors = LinearResidualFactors(np.asarray(A[lo:]), np.asarray(a[lo:]), loss=est["loss"], delta=est["delta"])
        estimate = solve_estimate(factors, prior, initial=eta_hat, tolerance=est["tolerance"],
                                  max_iterations=est["max_iterations"])
        est_done = perf_counter()
        ref, chan, s_now = reference_window(route, measured[:2], measured[2], s_guess,
                                            config["route"]["speed"], mpc.N, par.dt)
        solution = mpc.solve(measured, estimate.eta, ref, chan)
        if not solution.success:
            raise RuntimeError(f"step {t}: IPOPT {solution.status}")
        mpc.remember(solution)
        thrust = solution.inputs[0]
        bound = np.asarray(plant["disturbance_bound"], float)
        w = np.clip(np.asarray(plant["disturbance_std"]) * rng.normal(size=3), -bound, bound)
        x_next = step(x, thrust, eta_true, par, disturbance=w)
        measured_next = x_next + state_noise * rng.normal(size=x.size)
        Aj, aj = regression_block(measured, thrust, measured_next, par, noise)
        A.append(Aj)
        a.append(aj)
        lat, width = lateral_error(route, x[:2], route.project(x[:2], s_guess))
        dp = x[:2] - ref[0, :2]
        log["stage_cost"].append(float(dp @ dp + (x[3] - ref[0, 3]) ** 2))
        for key, value in (("x", x), ("u", thrust), ("eta", estimate.eta), ("lateral", lat), ("width", width),
                           ("solve_ms", 1e3 * solution.solve_time), ("est_ms", 1e3 * (est_done - started)),
                           ("status", solution.status), ("s", s_now), ("count", len(A) - 1)):
            log[key].append(value)
        x, measured, eta_hat, s_guess = x_next, measured_next, estimate.eta, s_now
        if s_now > route.length - 2.0:
            break
    out = {k: np.asarray(v) if k != "status" else v for k, v in log.items()}
    out["route"] = route
    out["eta_true"] = eta_true
    out["history_length"] = history_length
    out["prehistory_inputs"] = pre["inputs"]
    return out
