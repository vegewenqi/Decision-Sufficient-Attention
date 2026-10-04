"""ASV closed loop for Full, Arrival, Recent-k and Proposed (paper Sec. VII-B).

All methods share the plant, disturbance realization (paired seeds), MPC,
solver settings, release verifier, backup and deadline. The timed section of a
sampling instant spans data availability to the candidate-or-backup decision.
After it (untimed) the offline Full action at the same (x_t, record) and, for
certified releases, the same-branch audit are computed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from dsa.attention.asv_geometry import ASVGeometry, Envelopes, asv_geometry
from dsa.attention.selection import certify, top
from dsa.control.asv_kkt import ASVKKT
from dsa.control.asv_mpc import ASVMPC, reference_window
from dsa.estimation import (ASVRelativeFactors, GrowingFactors, HistoryCache, NonlinearHistoryCache,
                            QuadraticPrior, solve_estimate)
from dsa.models.asv import (ASVParameters, N_ETA, Route, generate_prehistory, generate_prehistory_relative,
                            measure, regression_block, step, water_state)

METHODS = ("Full", "Arrival", "Recent-k", "Proposed")


def make_prior(config):
    prior = config["prior"]
    return QuadraticPrior(np.asarray(prior["mean"], float), np.diag(1.0 / np.asarray(prior["std"], float) ** 2))


def make_route(config):
    route = config["route"]
    return Route(route["segments"], route["start"], route["heading"])


def metric_matrix(prior: QuadraticPrior, factors, eta, reference_blocks) -> np.ndarray:
    """M_eta (fixed per rollout): curvature of the initial record at its estimate, rescaled to
    a reference record of `reference_blocks` blocks, so its unit is the posterior standard
    deviation of that reference record for every history length."""
    _, _, hessian = factors.evaluate(eta)
    scale = 1.0 if reference_blocks is None else reference_blocks / factors.n_factors
    return (prior.precision + hessian) * scale


# ---------------------------------------------------------------------------
# Shared execution interface: fixed-plan verifier and shifted backup.
# ---------------------------------------------------------------------------
class ExecutionInterface:
    """Verifier re-simulates the candidate's first `check_steps` inputs at the
    vertices of an outer box around eta_hat and checks channel and thrust
    limits; the backup is the previously released plan shifted by one stage.
    This is a sampled-vertex check, not a sound robust verifier."""

    def __init__(self, config, route: Route):
        self.par = ASVParameters.from_config(config["vessel"])
        ex = config["execution"]
        self.check_steps, self.deadline = ex["check_steps"], ex["deadline_ms"] / 1e3
        self.outer = np.asarray(ex["outer_halfwidth"], float)
        self.route = route
        self.mpc_cfg = config["mpc"]
        self.backup_inputs = None
        corners = np.array(np.meshgrid(*[[-1, 1]] * N_ETA)).reshape(N_ETA, -1).T
        self.vertices = corners

    def verify(self, x0, inputs, eta_hat, chan) -> bool:
        lo, hi = self.mpc_cfg["thrust_min"] - 1e-6, self.mpc_cfg["thrust_max"] + 1e-6
        if np.any(inputs[: self.check_steps] < lo) or np.any(inputs[: self.check_steps] > hi):
            return False
        for v in self.vertices:
            eta = eta_hat + v * self.outer
            x = np.asarray(x0, float)
            for k in range(self.check_steps):
                x = step(x, inputs[k], eta, self.par)
                n = chan[k, :2]
                lateral = n @ x[:2] - chan[k, 2]
                if abs(lateral) > chan[k, 3] + self.mpc_cfg.get("verify_slack", 0.0):
                    return False
        return True

    def backup(self):
        if self.backup_inputs is None:
            return None
        return self.backup_inputs[0]

    def lock(self, inputs):
        """Store the shifted plan as the next backup."""
        self.backup_inputs = np.vstack((inputs[1:], inputs[-1:]))


@dataclass
class StepResult:
    u: np.ndarray
    eta: np.ndarray
    loaded: int
    certified: bool = False
    backup: bool = False
    deadline_miss: bool = False
    solution: object = None
    geometry: ASVGeometry | None = None
    certificate: object = None
    rounds: int = 1
    support: np.ndarray | None = None
    timing: dict = field(default_factory=dict)


class ArrivalCost:
    """Fixed-lag estimator with a recursively accumulated quadratic arrival cost."""

    def __init__(self, prior: QuadraticPrior):
        self.P = prior.precision.copy()
        self.q = prior.precision @ prior.mean

    def absorb(self, factors, indices, eta):
        if len(indices) == 0:
            return
        _, g, H = factors.evaluate(eta, indices=np.asarray(indices))
        self.P = self.P + H
        self.q = self.q + H @ eta - g

    def prior(self):
        return QuadraticPrior(np.linalg.solve(self.P, self.q), 0.5 * (self.P + self.P.T))


class Rollout:
    def __init__(self, config, seed, history_length, method, envelopes: Envelopes | None):
        self.config, self.method = config, method
        self.par = ASVParameters.from_config(config["vessel"])
        self.est = config["estimator"]
        self.att = config["attention"]
        rng = np.random.default_rng(seed)
        self.rng_plant = np.random.default_rng(10_000 + seed)  # paired across methods
        steps = config["eval_steps"]
        self.block_transitions = int(config["prehistory"].get("block_transitions", 1))
        capacity = history_length + steps // self.block_transitions + 2
        self.relative = config.get("factor_model", "affine") == "relative"
        if self.relative:
            self.factors = ASVRelativeFactors(capacity, self.block_transitions, self.par,
                                              config["prehistory"]["relative_sigma"], self.est["delta"],
                                              config["prehistory"]["region"])
            for block in generate_prehistory_relative(config, history_length, rng):
                self.factors.append(block["psi"], block["nu"], block["T"], block["u_log"], block["weights"])
        else:
            pre = generate_prehistory(config, history_length, rng)
            self.factors = GrowingFactors(capacity, 5 * self.block_transitions, N_ETA, loss=self.est["loss"],
                                          delta=self.est["delta"])
            self.factors.append(pre["A"], pre["a"], pre["weights"])
            prc = config["prehistory"]
            g0 = int(prc.get("gust_start_block", prc["maneuver_blocks"]))
            # Blocks of the disturbance episode that diagnostics flag before the evaluation starts.
            self.flagged = (np.arange(g0, min(g0 + int(prc.get("gust_blocks", 0)), history_length))
                            if prc.get("fault_flagged", False) else np.empty(0, dtype=int))
            if method != "Arrival":
                self.factors._w[self.flagged] = 0.0
        self.prior = make_prior(config)
        self.route = make_route(config)
        self.mpc = ASVMPC(config)
        self.kkt = ASVKKT(self.mpc)
        self.offline_mpc = ASVMPC(config)
        self.execution = ExecutionInterface(config, self.route)
        self.envelopes = envelopes
        self.pending = []
        self.cache = None
        self.noise = np.asarray(config["prehistory"]["residual_std"], float)
        self.state_noise = config["prehistory"]["state_noise"]
        self.eta_true = np.asarray(config["eta_true"], float)
        full0 = self._solve(np.arange(self.factors.n_factors), self.prior, self.prior.mean)
        self.metric = metric_matrix(self.prior, self.factors, full0.eta, self.att.get("metric_reference_blocks"))
        self.released_eta = full0.eta.copy()
        self.full_warm = full0.eta.copy()
        self.previous_geometry = None
        if method == "Proposed":
            cache_cls = NonlinearHistoryCache if self.relative else HistoryCache
            self.cache = cache_cls(self.factors, self.prior, self.metric, capacity=capacity)
            self.cache.store(np.arange(self.factors.n_factors), full0.eta)  # amortized preprocessing
        if method == "Arrival":
            self.arrival = ArrivalCost(self.prior)
            lag, eta = self.att["arrival_lag"], self.prior.mean.copy()
            n = self.factors.n_factors
            # Causal initialization over the pre-history (untimed): blocks leave in chunks.
            out = 0
            for end in range(lag, n + 1, 25):
                leaving = np.arange(out, max(end - lag, 0))
                self.arrival.absorb(self.factors, leaving, eta)
                out = max(end - lag, out)
                eta = self._solve(np.arange(out, end), self.arrival.prior(), eta).eta
            self.arrival.absorb(self.factors, np.arange(out, n - lag), eta)
            self.arrival_out = max(n - lag, out)
            # The flag arrives after the episode was summarized: raw blocks still in the
            # window can be dropped, absorbed blocks cannot be removed from the arrival term.
            self.factors._w[self.flagged] = 0.0
            self.released_eta = self._solve(np.arange(self.arrival_out, n), self.arrival.prior(), eta).eta

    def _solve(self, indices, prior, warm):
        return solve_estimate(self.factors, prior, initial=warm, indices=np.asarray(indices),
                              tolerance=self.est["tolerance"], max_iterations=self.est["max_iterations"])

    def observe(self, x):
        """Navigation output -> controller conditioning chi_t (fixed during the sampling instant)."""
        if self.relative:
            log_noise = self.config["prehistory"]["log_noise"]
            self.y, self.u_log = measure(x, self.eta_true, self.rng_plant, self.state_noise, log_noise)
            return water_state(self.y, self.released_eta)
        self.y = x + self.state_noise * self.rng_plant.normal(size=6)
        return self.y

    def record(self, u, x_next):
        """Append the transition to the pending block; full blocks become new factors."""
        y_prev, log_prev = self.y, getattr(self, "u_log", 0.0)
        chi_next = self.observe(x_next)
        if self.relative:
            self.pending.append((np.array([y_prev[2], self.y[2]]), np.stack((y_prev[3:], self.y[3:])),
                                 np.asarray(u, float), log_prev))
            if len(self.pending) == self.block_transitions:
                psi, nu, T, ulog = (np.array(z) for z in zip(*self.pending))
                self.factors.append(psi, nu, T, ulog, np.ones((self.block_transitions, 4)))
                self.pending = []
        else:
            self.pending.append(regression_block(y_prev, u, self.y, self.par, self.noise))
            if len(self.pending) == self.block_transitions:
                self.factors.append(np.vstack([A for A, _ in self.pending]),
                                    np.concatenate([a for _, a in self.pending]))
                self.pending = []
        return chi_next

    # -----------------------------------------------------------------------
    def decide(self, x, ref, chan) -> StepResult:
        count = self.factors.n_factors
        timing = {}
        t0 = perf_counter()
        if self.method == "Full":
            support, prior = np.arange(count), self.prior
        elif self.method == "Recent-k":
            support, prior = np.arange(max(count - self.att["recent_k"], 0), count), self.prior
        elif self.method == "Arrival":
            lag = self.att["arrival_lag"]
            leaving = np.arange(self.arrival_out, max(count - lag, self.arrival_out))
            self.arrival.absorb(self.factors, leaving, self.released_eta)
            self.arrival_out = max(count - lag, self.arrival_out)
            support, prior = np.arange(self.arrival_out, count), self.arrival.prior()
        else:
            return self._proposed(x, ref, chan, count, t0)
        estimate = self._solve(support, prior, self.released_eta)
        t1 = perf_counter()
        solution = self.mpc.solve(x, estimate.eta, ref, chan)
        t2 = perf_counter()
        timing.update(estimate_ms=1e3 * (t1 - t0), mpc_ms=1e3 * (t2 - t1))
        result = StepResult(solution.inputs[0].copy(), estimate.eta, support.size, solution=solution,
                            support=support, timing=timing)
        return self._release(result, x, chan, t0, ok=solution.success)

    def _proposed(self, x, ref, chan, count, t0) -> StepResult:
        att, cache, timing = self.att, self.cache, {}
        if not cache.cached[count - 1]:
            cache.store([count - 1], self.released_eta)  # newest block cached on arrival
        idx = np.arange(count)
        if self.att.get("key_type", "gradient") == "information":
            # Information key: cached Gauss-Newton information times the arrival-to-current displacement,
            # i.e. the cached gradient with its anchor-noise term removed.
            pull = np.einsum("lpq,q->lp", cache._quad_info[idx], self.prior.mean - self.released_eta)
            keys_w = cache.whiten_dual(pull)
        else:
            keys_w = cache.whiten_dual(cache.surrogate(self.prior.mean, idx))
        B_minus = cache.whitened_matrix(cache.reference_hessian(count))
        keys = -np.linalg.solve(B_minus, keys_w.T).T
        geo_prev = self.previous_geometry

        def scores(rank):
            if geo_prev is None or not geo_prev.valid:
                return np.linalg.norm(keys, axis=1)
            r = min(rank, geo_prev.singular_values.size)
            return np.linalg.norm((keys @ geo_prev.Vt[:r].T) * geo_prev.singular_values[:r], axis=1)

        t_keys = perf_counter()
        timing["keys_ms"] = 1e3 * (t_keys - t0)
        mandatory = np.arange(max(count - att["mandatory"], 0), count)
        selected = np.zeros(count, dtype=bool)
        selected[mandatory] = True
        rounds = 0
        warm = None
        for rank, budget in att["schedule"]:
            rounds += 1
            target = count if budget < 0 else min(count, mandatory.size + budget)
            selected[top(scores(rank), selected, target - int(selected.sum()))] = True
            support = np.flatnonzero(selected)
            ta = perf_counter()
            estimate = self._solve(support, self.prior, self.released_eta)
            cache.store(support, estimate.eta)  # refresh-on-retrieval
            tb = perf_counter()
            solution = self.mpc.solve(x, estimate.eta, ref, chan, warm=warm)
            warm = (solution.z, solution.lam_g, solution.lam_x)
            tc = perf_counter()
            timing["estimate_ms"] = timing.get("estimate_ms", 0) + 1e3 * (tb - ta)
            timing["mpc_ms"] = timing.get("mpc_ms", 0) + 1e3 * (tc - tb)
            if not solution.success:
                continue
            full_support = support.size == count
            lin = self.kkt.linearize(solution)
            geometry = asv_geometry(lin, cache.chol, att["delta_u"], self.envelopes)
            certificate = certify(cache, count, support, estimate, geometry, min(rank, 5), att["beta"],
                                  radius_iterations=att.get("radius_iterations", 8))
            td = perf_counter()
            timing["certify_ms"] = timing.get("certify_ms", 0) + 1e3 * (td - tc)
            if certificate.passed or full_support:
                self.previous_geometry = geometry if geometry.valid else self.previous_geometry
                result = StepResult(solution.inputs[0].copy(), estimate.eta, support.size,
                                    certified=certificate.passed, solution=solution, geometry=geometry,
                                    certificate=certificate, rounds=rounds, support=support, timing=timing)
                return self._release(result, x, chan, t0, ok=True)
        result = StepResult(None, self.released_eta, count, rounds=rounds, timing=timing)
        return self._release(result, x, chan, t0, ok=False)

    def _release(self, result: StepResult, x, chan, t0, ok: bool) -> StepResult:
        tv = perf_counter()
        verified = ok and result.u is not None and self.execution.verify(
            x, result.solution.inputs, result.eta, chan)
        elapsed = perf_counter() - t0
        result.deadline_miss = elapsed > self.execution.deadline
        # Full is the offline reference: its deadline misses are recorded but not enforced.
        if verified and (not result.deadline_miss or self.method == "Full"):
            self.execution.lock(result.solution.inputs)
            self.mpc.remember(result.solution)
            self.released_eta = result.eta.copy()
        else:
            backup = self.execution.backup()
            result.backup = True
            result.certified = False
            result.u = backup if backup is not None else (result.u if result.u is not None else np.zeros(2))
            if self.execution.backup_inputs is not None:
                self.execution.lock(self.execution.backup_inputs)
        result.timing["verify_ms"] = 1e3 * (perf_counter() - tv)
        result.timing["total_ms"] = 1e3 * (perf_counter() - t0)
        return result


def run_rollout(config, seed, history_length, method, envelopes=None, steps=None, audit=True,
                keep_trace=False) -> dict:
    roll = Rollout(config, seed, history_length, method, envelopes)
    par, att = roll.par, roll.att
    x = np.array([*config["route"]["start"], config["route"]["heading"], config["route"]["speed"], 0.0, 0.0])
    measured = roll.observe(x)
    s_guess = 0.0
    plant = config["plant"]
    bound = np.asarray(plant["disturbance_bound"], float)
    rows = []
    for t in range(steps or config["eval_steps"]):
        ref, chan, s_now = reference_window(roll.route, measured[:2], measured[2], s_guess,
                                            config["route"]["speed"], roll.mpc.N, par.dt)
        result = roll.decide(measured, ref, chan)
        count = roll.factors.n_factors
        # ---- untimed offline comparison at the same (x_t, record) ----------
        full = roll._solve(np.arange(count), roll.prior, roll.full_warm)
        roll.full_warm = full.eta
        u_full = roll.offline_mpc.solve(measured, full.eta, ref, chan).inputs[0]
        row = {"t": t, "count": count, "loaded": result.loaded, "certified": result.certified,
               "backup": result.backup, "deadline_miss": result.deadline_miss, "rounds": result.rounds,
               "input_error": float(np.linalg.norm(result.u - u_full) / att["delta_u"]),
               "eta_error_M": float(np.sqrt((result.eta - full.eta) @ roll.metric @ (result.eta - full.eta))),
               **{k: v for k, v in result.timing.items()}}
        if result.certificate is not None:
            row.update(E=result.certificate.E, e_eta_bound=result.certificate.e_eta,
                       cert_reason=result.certificate.reason)
        if audit and result.certified and result.loaded < count:
            row.update(asv_audit(roll, result, full.eta, measured, ref, chan))
        if keep_trace:
            row["x"] = x.tolist()
            row["u"] = np.asarray(result.u).tolist()
            if result.support is not None and method == "Proposed":
                row["support"] = result.support.tolist()
        lat_point, heading, width = roll.route.sample(roll.route.project(x[:2], s_guess))
        normal = np.array([-np.sin(heading), np.cos(heading)])
        row["lateral_ratio"] = float(abs(normal @ (x[:2] - lat_point)) / width)
        dp = x[:2] - ref[0, :2]
        row["stage_cost"] = float(dp @ dp + (x[3] - ref[0, 3]) ** 2 + 1e-4 * np.sum(np.asarray(result.u) ** 2))
        rows.append(row)
        # ---- plant -----------------------------------------------------------
        w = np.clip(np.asarray(plant["disturbance_std"]) * roll.rng_plant.normal(size=3), -bound, bound)
        x_next = step(x, result.u, roll.eta_true, par, disturbance=w)
        measured_next = roll.record(result.u, x_next)
        x, measured, s_guess = x_next, measured_next, s_now
        if s_now > roll.route.length - 2.0:
            break
    return {"method": method, "seed": seed, "history_length": history_length, "rows": rows}


def asv_audit(roll: Rollout, result: StepResult, full_eta, x, ref, chan) -> dict:
    """Same-branch continuation check: re-solve the MPC at the full estimate warm
    from the candidate; compare active set, signature bound and input bound."""
    att = roll.att
    geo, cert = result.geometry, result.certificate
    sol = roll.offline_mpc.solve(x, full_eta, ref, chan, warm=(result.solution.z, result.solution.lam_g, result.solution.lam_x))
    lin = roll.kkt.linearize(sol) if sol.success else None
    e_eta = float(np.sqrt((full_eta - result.eta) @ roll.metric @ (full_eta - result.eta)))
    tol = att.get("audit_tolerance", 1e-3)
    checks = {"estimator_bound": e_eta <= cert.e_eta + tol}
    if e_eta <= 1e-10:  # identical information state: the continuation is the candidate itself
        return {"e_psi_actual": 0.0, "e_eta_actual": e_eta, "audit_checks": checks,
                "discrepancy": not all(checks.values())}
    if lin is None or not lin.supported or lin.row_keys != geo.row_keys:
        checks["active_set_preserved"] = False
        e_psi = np.nan
    else:
        checks["active_set_preserved"] = lin.active_keys == geo.active_keys
        e_psi = float(np.linalg.norm(geo.weights * (lin.signature - geo.signature)))
        checks["signature_bound"] = e_psi <= cert.E + tol
        checks["input_bound"] = float(np.linalg.norm(lin.signature[:2] - geo.signature[:2])) < (1 - att["beta"]) * att["delta_u"] + tol
    return {"e_psi_actual": e_psi, "e_eta_actual": e_eta, "audit_checks": checks,
            "discrepancy": not all(checks.values())}
