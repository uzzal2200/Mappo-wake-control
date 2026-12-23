"""Controllers, steady-state / dynamic evaluation protocols and the paper's metrics."""
from __future__ import annotations
import time
import numpy as np
from .env import WakeFarmEnv
from .wind import SPEED_BINS

_ENVS: dict = {}


def get_env(cfg, rows, cols, B, grid=None):
    key = (rows, cols, B, grid or cfg["floris"]["grid_points_eval"], id(cfg))
    if key not in _ENVS:
        _ENVS[key] = WakeFarmEnv(cfg, rows, cols, B, grid or cfg["floris"]["grid_points_eval"])
    return _ENVS[key]


# ----------------------------------------------------------------------------- controllers
class Controller:
    smooth = False

    def bind(self, idx): pass
    def reset(self, env): pass
    def act(self, o, env): raise NotImplementedError


class Greedy(Controller):
    def act(self, o, env): return np.zeros((env.B, env.N, 2))


class FixedYaw(Controller):
    """Drives each turbine to a (per-condition) target yaw at the rate limit (used for static yaw and MPC)."""

    def __init__(self, target=None, static_offset=None):
        self.target, self.offset, self.idx = target, static_offset, None

    def bind(self, idx): self.idx = idx

    def act(self, o, env):
        tgt = self.offset * env.windward if self.offset is not None else self.target[self.idx]
        a = np.zeros((env.B, env.N, 2))
        a[..., 0] = np.clip(tgt - env.yaw, -env.scale[0], env.scale[0])
        return a


class PolicyController(Controller):
    smooth = True

    def __init__(self, fn): self.fn = fn
    def act(self, o, env): return self.fn(o)


def quantize_ti(cfg, cond):
    """FLORIS 3.4 takes one TI per batch: sort by TI, chunk by the evaluation batch size and give every chunk its mean TI.
    Applying this once to a wind set makes policies, greedy and the MPC reference see exactly the same conditions."""
    B, order = cfg["eval"]["batch"], np.argsort(cond["ti"])
    ti = np.array(cond["ti"], float)
    for s in range(0, len(ti), B):
        ti[order[s:s + B]] = ti[order[s:s + B]].mean()
    return {**cond, "ti": ti}


# ----------------------------------------------------------------------------- steady-state protocol
def run_conditions(cfg, ctrl, cond, rows, cols, steps=None, grid=None):
    """Settle `ctrl` on every wind condition (batched, sorted by TI). Returns dict(P, Pg, yaw)."""
    B, n = cfg["eval"]["batch"], len(cond["ws"])
    steps = steps or cfg["eval"]["settle_steps"]
    env = get_env(cfg, rows, cols, B, grid)
    out = dict(P=np.zeros((n, env.N)), Pg=np.zeros((n, env.N)), yaw=np.zeros((n, env.N)))
    order = np.argsort(cond["ti"])
    for s in range(0, n, B):
        idx = order[s:s + B]
        pad = np.concatenate([idx, np.full(B - len(idx), idx[-1])])
        ctrl.bind(pad)
        o = env.reset(cond["ws"][pad], cond["wd"][pad], cond["ti"][pad])
        ctrl.reset(env)
        for _ in range(steps):
            o, _, _ = env.step(ctrl.act(o, env), smooth=ctrl.smooth)
        k = len(idx)
        out["P"][idx], out["Pg"][idx], out["yaw"][idx] = env.P[:k], env.Pg[:k], env.yaw[:k]
    return out


def gain_pct(res):
    return float(100.0 * (res["P"].sum() / res["Pg"].sum() - 1.0))


def aligned_mask(wd, tol):
    d = np.abs(((wd[:, None] - np.array([0, 90, 180, 270, 360])[None]) + 180) % 360 - 180)
    return d.min(1) <= tol


def summarize(cfg, res, mpc, cond, rated_total):
    """AEP gain, RMSE_P (MW) and yaw RMSE (deg) vs. the FLORIS-MPC upper bound over aligned-sector conditions."""
    m = aligned_mask(cond["wd"], cfg["eval"]["aligned_tol"])
    m = m if m.any() else np.ones_like(m)
    ps, pm = res["P"].sum(1) / 1e6, mpc["P"].sum(1) / 1e6
    sel = {k: v[m] for k, v in res.items()}
    return dict(aep=gain_pct(res), aep_aligned=gain_pct(sel), rmse_p=float(np.sqrt(np.mean((ps[m] - pm[m]) ** 2))),
                yaw_rmse=float(np.sqrt(np.mean((res["yaw"][m] - mpc["yaw"][m]) ** 2))),
                cf_delta=float((res["P"].sum(1) - res["Pg"].sum(1)).mean() / rated_total))


def by_speed_bin(res, cond):
    """Energy-weighted AEP gain per wind-speed bin; weights = share of greedy energy (reconciles to overall)."""
    rows, tot = [], res["Pg"].sum()
    for lo, hi in SPEED_BINS:
        m = (cond["ws"] >= lo) & (cond["ws"] < hi + (cond["ws"].max() >= hi) * (hi == 25))
        g = 100 * (res["P"][m].sum() / res["Pg"][m].sum() - 1) if m.any() and res["Pg"][m].sum() > 0 else 0.0
        rows.append(dict(bin=f"{lo}-{hi}", weight=100 * res["Pg"][m].sum() / tot, gain=g))
    return rows


# ----------------------------------------------------------------------------- dynamic protocol (YAI, Fig. 12-13)
def _ou_path(rng, steps, B, sigma, theta=0.1):
    x, out = np.zeros(B), np.zeros((steps + 1, B))
    for t in range(1, steps + 1):
        x = x * (1 - theta) + rng.normal(0, sigma, B)
        out[t] = x
    return out


def dynamic_travel(cfg, ctrl, cond, rows, cols, seed=0):
    """Nacelle-heading travel (wind tracking + steering) relative to a greedy controller that only tracks the wind."""
    ev, B = cfg["eval"], cfg["eval"]["dyn_envs"]
    env, rng = get_env(cfg, rows, cols, B), np.random.default_rng(seed)
    ctrl.bind(np.arange(B))
    o = env.reset(cond["ws"][:B], cond["wd"][:B], cond["ti"][:B])
    ctrl.reset(env)
    for _ in range(ev["settle_steps"]):
        o, _, _ = env.step(ctrl.act(o, env), smooth=ctrl.smooth)
    path = _ou_path(rng, ev["dyn_steps"], B, ev["ou_sigma"])
    wd0, tc, tg = cond["wd"][:B].copy(), np.zeros((B, env.N)), np.zeros((B, env.N))
    for t in range(1, ev["dyn_steps"] + 1):
        env.set_wind(cond["ws"][:B], wd0 + path[t], cond["ti"][:B])
        o, _, info = env.step(ctrl.act(o, env), smooth=ctrl.smooth)
        dw = np.clip(path[t] - path[t - 1], -env.scale[0], env.scale[0])[:, None]
        tc += np.abs(dw + info["dyaw"])
        tg += np.abs(dw) * np.ones((1, env.N))
    return tc.sum(0) / tg.sum(0) * 1.0, tc.sum() / tg.sum()          # per-turbine ratio, farm YAI


def timeseries(cfg, ctrl, rows, cols, seed=0, minutes=60, ws=9.0):
    """Fig. 13: 15-degree wind-direction shift between t=20 and 30 min (10 s steps)."""
    n, rng = minutes * 6, np.random.default_rng(seed)
    env = get_env(cfg, rows, cols, 1)
    ramp = np.clip((np.arange(n + 1) - 120) / 60.0, 0, 1) * 15.0
    wd = 270 + ramp + _ou_path(rng, n, 1, 0.4, 0.15)[:, 0]
    ctrl.bind(np.zeros(1, int))
    o = env.reset([ws], [wd[0]], 0.08)
    ctrl.reset(env)
    up = [r * cols for r in range(min(3, rows))]
    rec = dict(t=[], wd=[], heading=[], heading_greedy=[], p_up=[], p_up_greedy=[], travel=[], travel_greedy=[])
    hg, tr, trg = wd[0], 0.0, 0.0
    for t in range(1, n + 1):
        env.set_wind([ws], [wd[t]], 0.08)
        prev_head = wd[t - 1] + env.yaw[0, 0]
        o, _, info = env.step(ctrl.act(o, env), smooth=ctrl.smooth)
        head = wd[t] + env.yaw[0, 0]
        new_hg = hg + np.clip(wd[t] - hg, -3, 3)
        tr, trg, hg2 = tr + abs(head - prev_head), trg + abs(new_hg - hg), new_hg
        hg = hg2
        for k, v in zip(rec, [t / 6, wd[t], head, hg, env.P[0, up].sum() / 1e6, env.Pg[0, up].sum() / 1e6, tr, trg]):
            rec[k].append(float(v))
    return rec


def inference_ms(ctrl, cfg, rows, cols, reps=50):
    """Wall-clock policy inference time per control step (one wind condition, N agents)."""
    env = get_env(cfg, rows, cols, 1, grid=1)
    o = env.reset([9.0], [270.0], 0.08)
    ctrl.bind(np.zeros(1, int))
    ctrl.act(o, env)
    t0 = time.perf_counter()
    for _ in range(reps):
        ctrl.act(o, env)
    return 1e3 * (time.perf_counter() - t0) / reps
