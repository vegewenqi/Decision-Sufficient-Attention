"""Planar ASV (paper eq. asv_model), regression blocks, routes and pre-history.

State x = (p_x, p_y, psi, u, v, r), input f = (T_L, T_R), regime
eta = (v_cx, v_cy, d, kappa_L, kappa_R). Dynamics are discretized by forward
Euler with sample time dt, so every one-step transition gives a residual that
is affine in eta (paper eq. asv_data_factor):

  p+   = p + dt (R(psi) nu_12 + v_c)
  psi+ = psi + dt r
  nu+  = nu + dt M^{-1} (B(kappa) f - C(nu) nu - d D0(nu) nu + d_w)

with D0(nu) nu = ((Xu + Xuu|u|_s) u, (Yv + Yvv|v|_s) v, (Nr + Nrr|r|_s) r) and
the smooth absolute value |s|_s = sqrt(s^2 + eps^2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_X, N_U, N_ETA = 6, 2, 5
ETA_NAMES = ("v_cx", "v_cy", "d", "kappa_L", "kappa_R")


@dataclass(frozen=True)
class ASVParameters:
    dt: float = 0.2
    m11: float = 60.0
    m22: float = 80.0
    m33: float = 20.0
    Xu: float = 20.0
    Xuu: float = 15.0
    Yv: float = 40.0
    Yvv: float = 40.0
    Nr: float = 10.0
    Nrr: float = 8.0
    half_beam: float = 0.4
    abs_eps: float = 0.05

    @classmethod
    def from_config(cls, config: dict) -> "ASVParameters":
        return cls(**config)

    @property
    def mass(self) -> np.ndarray:
        return np.array([self.m11, self.m22, self.m33])


def _sabs(value, eps, lib=np):
    return lib.sqrt(value * value + eps * eps)


def drag_basis(nu, par: ASVParameters, lib=np):
    """D0(nu) nu, the drag force for d = 1."""
    u, v, r = nu[0], nu[1], nu[2]
    e = par.abs_eps
    return [(par.Xu + par.Xuu * _sabs(u, e, lib)) * u,
            (par.Yv + par.Yvv * _sabs(v, e, lib)) * v,
            (par.Nr + par.Nrr * _sabs(r, e, lib)) * r]


def coriolis(nu, par: ASVParameters):
    u, v, r = nu[0], nu[1], nu[2]
    return [-par.m22 * v * r, par.m11 * u * r, (par.m22 - par.m11) * u * v]


def thrust_columns(thrust, par: ASVParameters):
    """Generalized force of each thruster (per unit gain): columns for kappa_L, kappa_R."""
    T_L, T_R = thrust[0], thrust[1]
    return [T_L, 0.0, -par.half_beam * T_L], [T_R, 0.0, par.half_beam * T_R]


def step(x, thrust, eta, par: ASVParameters, disturbance=None):
    """Forward-Euler plant step (numpy)."""
    x = np.asarray(x, dtype=float)
    p, psi, nu = x[:2], x[2], x[3:]
    c, s = np.cos(psi), np.sin(psi)
    rotation = np.array([[c, -s], [s, c]])
    drag = np.asarray(drag_basis(nu, par))
    cor = np.asarray(coriolis(nu, par))
    left, right = (np.asarray(col, dtype=float) for col in thrust_columns(thrust, par))
    force = eta[3] * left + eta[4] * right - cor - eta[2] * drag
    if disturbance is not None:
        force = force + disturbance
    x_next = np.empty(N_X)
    x_next[:2] = p + par.dt * (rotation @ nu[:2] + eta[:2])
    x_next[2] = psi + par.dt * nu[2]
    x_next[3:] = nu + par.dt * force / par.mass
    return x_next


def regression_block(x, thrust, x_next, par: ASVParameters, noise_std):
    """Affine residual A eta - a (5 rows) for one measured transition, whitened by noise."""
    x, x_next = np.asarray(x, dtype=float), np.asarray(x_next, dtype=float)
    p, psi, nu = x[:2], x[2], x[3:]
    c, s = np.cos(psi), np.sin(psi)
    rotation = np.array([[c, -s], [s, c]])
    dt, mass = par.dt, par.mass
    A = np.zeros((5, N_ETA))
    a = np.zeros(5)
    A[0, 0] = A[1, 1] = dt
    a[:2] = x_next[:2] - p - dt * rotation @ nu[:2]
    drag = np.asarray(drag_basis(nu, par))
    cor = np.asarray(coriolis(nu, par))
    left, right = (np.asarray(col, dtype=float) for col in thrust_columns(thrust, par))
    A[2:, 2] = -dt * drag / mass
    A[2:, 3] = dt * left / mass
    A[2:, 4] = dt * right / mass
    a[2:] = x_next[3:] - nu + dt * cor / mass
    scale = 1.0 / np.asarray(noise_std, dtype=float)
    return A * scale[:, None], a * scale


# ---------------------------------------------------------------------------
# Route geometry: polyline centerline with circular-arc corners.
# ---------------------------------------------------------------------------
class Route:
    """Arc-length parametrized centerline sampled densely; channel half-width per sample."""

    def __init__(self, segments: list[dict], start, heading, ds: float = 0.05):
        points, headings, widths, speeds = [np.asarray(start, float)], [float(heading)], [], []
        p, psi = np.asarray(start, float), float(heading)
        for seg in segments:
            length = seg["length"] if seg["type"] == "straight" else abs(seg["angle"]) * seg["radius"]
            n = max(int(round(length / ds)), 1)
            h = length / n
            for _ in range(n):
                if seg["type"] == "straight":
                    p = p + h * np.array([np.cos(psi), np.sin(psi)])
                else:
                    dpsi = np.sign(seg["angle"]) * h / seg["radius"]
                    mid = psi + 0.5 * dpsi
                    p = p + h * np.array([np.cos(mid), np.sin(mid)])
                    psi = psi + dpsi
                points.append(p.copy())
                headings.append(psi)
                widths.append(seg["half_width"])
                speeds.append(seg.get("speed", np.nan))
        widths.append(widths[-1])
        speeds.append(speeds[-1])
        self.speeds = np.asarray(speeds)
        self.points = np.asarray(points)
        self.headings = np.asarray(headings)
        self.half_widths = np.asarray(widths)
        steps = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.s = np.concatenate(([0.0], np.cumsum(steps)))
        self.length = float(self.s[-1])

    def project(self, position, s_guess=None, window=8.0) -> float:
        position = np.asarray(position, float)
        mask = slice(None)
        if s_guess is not None:
            mask = (self.s > s_guess - 1.0) & (self.s < s_guess + window)
            if not np.any(mask):
                mask = slice(None)
        candidates = np.flatnonzero(np.ones_like(self.s, bool) if isinstance(mask, slice) else mask)
        d = np.linalg.norm(self.points[candidates] - position, axis=1)
        return float(self.s[candidates[np.argmin(d)]])

    def sample(self, s):
        s = np.clip(np.asarray(s, float), 0.0, self.length)
        idx = np.clip(np.searchsorted(self.s, s), 0, self.s.size - 1)
        return self.points[idx], self.headings[idx], self.half_widths[idx]

    def speed(self, s):
        s = np.clip(np.asarray(s, float), 0.0, self.length)
        return self.speeds[np.clip(np.searchsorted(self.s, s), 0, self.s.size - 1)]


def unwrap_near(angle, reference):
    return reference + (angle - reference + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# Pre-history generator: a simple heading/speed pilot ignorant of eta.
# ---------------------------------------------------------------------------
def pilot(x, speed_ref, heading_ref, par: ASVParameters, limits):
    u, r = x[3], x[5]
    psi_err = unwrap_near(heading_ref, x[2]) - x[2]
    drag = par.Xu * u + par.Xuu * abs(u) * u
    surge = drag + par.m11 * 1.2 * (speed_ref - u)
    yaw = par.m33 * (1.5 * psi_err - 2.0 * r) + par.Nr * r
    T_L = 0.5 * (surge - yaw / par.half_beam)
    T_R = 0.5 * (surge + yaw / par.half_beam)
    return np.clip([T_L, T_R], limits[0], limits[1])


def generate_prehistory(config: dict, n_blocks: int, rng) -> dict:
    """Simulate n_blocks transitions. The oldest `maneuver_blocks` contain turns,
    asymmetric thrust and speed changes; the rest is near-constant straight running.
    Returns raw measured transitions and the regression record (oldest first)."""
    par = ASVParameters.from_config(config["vessel"])
    eta = np.asarray(config["eta_true"], float)
    pre = config["prehistory"]
    limits = (config["mpc"]["thrust_min"], config["mpc"]["thrust_max"])
    noise = np.asarray(pre["residual_std"], float)
    x = np.array([0.0, 0.0, 0.0, pre["cruise_speed"], 0.0, 0.0])
    n_man = min(pre["maneuver_blocks"], n_blocks)
    A, a, W, states, inputs = [], [], [], [], []
    measured = x + pre["state_noise"] * rng.normal(size=N_X)
    nt = int(pre.get("block_transitions", 1))
    for j in range(n_blocks * nt):
        t = j * par.dt
        if j < n_man * nt:
            speed = pre["cruise_speed"] + 0.6 * np.sign(np.sin(2 * np.pi * t / 9.0))
            heading = 0.6 * np.sign(np.sin(2 * np.pi * t / 7.0))
        else:
            speed = pre["loiter_speed"]
            heading = pre.get("loiter_heading_amplitude", 0.0) * np.sin(2 * np.pi * t / 60.0)
        n_gust = int(pre.get("gust_blocks", 0))
        g0 = int(pre.get("gust_start_block", n_man))
        gust = g0 * nt <= j < (g0 + n_gust) * nt
        moored = j >= max(n_man, g0 + n_gust) * nt and pre.get("idle_mode") == "moored"
        if gust:
            # Sudden large unmodeled disturbance (e.g. a towline or wave/wind episode).
            if j >= n_man * nt:
                speed, heading = pre["cruise_speed"], 0.0
            thrust = pilot(measured, speed, heading, par, limits)
            w = np.asarray(pre["disturbance_std"], float) * rng.normal(size=3) + np.asarray(pre["gust_force"], float)
            x_next = step(x, thrust, eta, par, disturbance=w)
        elif moored:
            # Moored with thrusters off: the hull is held, so the record is nearly uninformative.
            thrust = np.zeros(2)
            x = np.r_[x[:3], 0.0, 0.0, 0.0]
            x_next = x.copy()
        elif j >= n_man * nt and pre.get("idle_mode") == "drift":
            # Thrusters off, the hull drifts under the disturbance: weak but nonzero drag information.
            thrust = np.zeros(2)
            w = np.asarray(pre["disturbance_std"], float) * rng.normal(size=3)
            x_next = step(x, thrust, eta, par, disturbance=w)
        else:
            thrust = pilot(measured, speed, heading, par, limits)
            w = np.asarray(pre["disturbance_std"], float) * rng.normal(size=3)
            x_next = step(x, thrust, eta, par, disturbance=w)
        measured_next = x_next + pre["state_noise"] * rng.normal(size=N_X)
        if moored:
            # The mooring holds the hull: navigation reports zero body velocity.
            measured_next[3:] = 0.0
            measured = np.r_[measured[:3], 0.0, 0.0, 0.0]
        Aj, aj = regression_block(measured, thrust, measured_next, par, noise)
        if rng.uniform() < pre["outlier_rate"]:
            aj = aj + pre["outlier_scale"] * rng.normal(size=aj.size)
        A.append(Aj)
        a.append(aj)
        fix = j < n_man * nt or pre.get("loiter_position_fix", True)
        W.append([1.0 if fix else 0.0] * 2 + [1.0] * 3)  # position rows need a georeferenced fix
        states.append(measured)
        inputs.append(thrust)
        x, measured = x_next, measured_next
    A = np.asarray(A).reshape(n_blocks, nt * 5, N_ETA)
    a = np.asarray(a).reshape(n_blocks, nt * 5)
    return {"A": A, "a": a, "weights": np.asarray(W).reshape(n_blocks, nt * 5), "states": np.asarray(states),
            "inputs": np.asarray(inputs), "final_state": x, "final_measured": measured}


# ---------------------------------------------------------------------------
# Ground-referenced measurements (nonlinear factor model, see estimation/asv_factors.py)
# ---------------------------------------------------------------------------
def ground_velocity(x, eta):
    """nu_g = nu + (R(psi)^T v_c, 0): body velocity over ground."""
    c, s = np.cos(x[2]), np.sin(x[2])
    return x[3:] + np.array([c * eta[0] + s * eta[1], -s * eta[0] + c * eta[1], 0.0])


def measure(x, eta, rng, state_noise, log_noise):
    """Navigation output y = (p, psi, nu_g) and the speed-log reading (water-relative surge)."""
    y = np.r_[x[:3], ground_velocity(x, eta)] + state_noise * rng.normal(size=N_X)
    return y, x[3] + log_noise * rng.normal()


def water_state(y, eta):
    """Controller state from navigation output using an information-state estimate."""
    c, s = np.cos(y[2]), np.sin(y[2])
    return np.r_[y[:3], y[3:] - np.array([c * eta[0] + s * eta[1], -s * eta[0] + c * eta[1], 0.0])]


def generate_prehistory_relative(config: dict, n_blocks: int, rng) -> list[dict]:
    """Oldest first: maneuver blocks (no speed log), moored blocks (no data), then
    `transit_blocks` of straight running with the speed log (newest)."""
    par = ASVParameters.from_config(config["vessel"])
    eta = np.asarray(config["eta_true"], float)
    pre = config["prehistory"]
    limits = (config["mpc"]["thrust_min"], config["mpc"]["thrust_max"])
    nt = int(pre["block_transitions"])
    n_man = min(pre["maneuver_blocks"], n_blocks)
    n_tr = min(pre["transit_blocks"], n_blocks - n_man)
    x = np.array([0.0, 0.0, 0.0, pre["cruise_speed"], 0.0, 0.0])
    sn, ln = pre["state_noise"], pre["log_noise"]
    blocks = []
    j = 0
    for block in range(n_blocks):
        phase = "maneuver" if block < n_man else ("transit" if block >= n_blocks - n_tr else "moored")
        psi, nu, T, ulog = np.zeros((nt, 2)), np.zeros((nt, 2, 3)), np.zeros((nt, 2)), np.zeros(nt)
        weights = np.zeros((nt, 4))
        for i in range(nt):
            t = j * par.dt
            j += 1
            if phase == "moored":
                continue
            if phase == "maneuver":
                speed = pre.get("maneuver_speed", pre["cruise_speed"]) + pre.get("maneuver_speed_amplitude", 0.6) * np.sign(np.sin(2 * np.pi * t / 9.0))
                heading = 0.6 * np.sign(np.sin(2 * np.pi * t / 7.0))
            else:
                speed, heading = pre["cruise_speed"], pre.get("transit_heading", 0.0)
            y, log_value = measure(x, eta, rng, sn, ln)
            thrust = pilot(water_state(y, eta), speed, heading, par, limits)
            w = np.asarray(pre["disturbance_std"], float) * rng.normal(size=3)
            x_next = step(x, thrust, eta, par, disturbance=w)
            y_next, _ = measure(x_next, eta, rng, sn, ln)
            psi[i] = (y[2], y_next[2])
            nu[i] = (y[3:], y_next[3:])
            T[i], ulog[i] = thrust, log_value
            weights[i] = (1.0, 1.0, 1.0, 1.0 if phase == "transit" else 0.0)
            if rng.uniform() < pre["outlier_rate"]:
                nu[i, 1] += pre["outlier_scale"] * pre["state_noise"] * rng.normal(size=3)
            x = x_next
        blocks.append({"psi": psi, "nu": nu, "T": T, "u_log": ulog, "weights": weights, "phase": phase})
    return blocks
