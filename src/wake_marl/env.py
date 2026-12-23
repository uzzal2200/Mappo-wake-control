"""Vectorised FLORIS v3.4 wind-farm environment (B parallel wind conditions, N turbine agents).

Action  : per-turbine increments [d_yaw, d_pitch] in physical units (deg), EMA-smoothed and rate-limited.
Obs     : [U, yaw, pitch, TI, P, dP, phi_wind, {d_ij, phi_ij} x K]  -> 7 + 2K  (Eq. 10)
Reward  : r_power + r_load + r_wake + r_smooth (Eqs. 13-17).
Notes   : FLORIS 3.4 is steady state and has no coupled Cp(lambda, beta) surface, so pitch is carried in the
          state / load penalty but does not change power (see paper, Section 3.3).
TI      : FLORIS 3.4 takes one TI per batch; evaluation sorts conditions by TI so batches stay narrow.
Yaw sign: in FLORIS 3.4, positive yaw deflects the wake towards the *right* of the flow (-y for westerly wind).
"""
from __future__ import annotations
import copy
import numpy as np
import yaml
from floris.tools import FlorisInterface
from .config import ROOT


def build_layout(rows, cols, spacing):
    xs, ys = np.meshgrid(np.arange(cols) * spacing, np.arange(rows) * spacing)
    return xs.ravel(), ys.ravel()                      # index = row * cols + col; column 0 is windward for 270 deg


class WakeFarmEnv:
    def __init__(self, cfg, rows, cols, n_envs, grid_points=None):
        self.cfg, e, f = cfg, cfg["env"], cfg["floris"]
        self.rows, self.cols, self.N, self.B = rows, cols, rows * cols, n_envs
        self.K, self.D, self.T = e["k_neighbors"], f["rotor_D"], e["episode_steps"]
        self.range = e["neighbor_range_D"] * self.D
        self.rated = f["rated_power_mw"] * 1e6
        self.scale = np.array([e["d_yaw"], e["d_pitch"]])
        fl = yaml.safe_load(open(ROOT / f["config"]))
        fl["solver"]["turbine_grid_points"] = grid_points or f["grid_points_train"]
        self.fi = FlorisInterface(copy.deepcopy(fl))
        self.x, self.y = build_layout(rows, cols, f["spacing_D"] * self.D)
        self.fi.reinitialize(layout_x=self.x, layout_y=self.y)
        self.w = dict(cfg["reward"])
        self.ds = 7 + 2 * self.K
        self._yaw0 = np.zeros((self.B, self.N))

    # ------------------------------------------------------------------ wind & geometry
    def set_wind(self, ws, wd, ti):
        ws, wd = (np.broadcast_to(np.asarray(a, float), (self.B,)).copy() for a in (ws, wd))
        ti = float(np.mean(ti))          # FLORIS 3.4 accepts a single TI per batch -> use the batch mean
        self.ws, self.wd, self.ti = ws, wd, ti
        self.phi_wind = ((wd - 270 + 180) % 360 - 180) / 180.0
        self.fi.reinitialize(wind_speeds=ws, wind_directions=wd, turbulence_intensity=ti, time_series=True)
        self._geometry()
        self.Pg = self._run(self._yaw0)[0]                       # greedy power (B, N)

    def _geometry(self):
        D, R, K = self.D, self.range, self.K
        a = np.radians(self.wd)
        ux, uy = -np.sin(a)[:, None, None], -np.cos(a)[:, None, None]       # flow direction
        dx = (self.x[:, None] - self.x[None, :])[None]
        dy = (self.y[:, None] - self.y[None, :])[None]
        s = dx * ux + dy * uy               # >0: j is upstream of i
        l = -dx * uy + dy * ux              # lateral offset of i relative to j (left positive)
        dist = np.broadcast_to(np.hypot(dx, dy), s.shape)
        valid = (dist > 0) & (dist <= R) & (s >= -0.5 * D)
        idx = np.argsort(np.where(valid, dist, np.inf), axis=2)[:, :, :K]
        mask = np.take_along_axis(valid, idx, 2)
        if idx.shape[2] < K:                                  # farms with fewer than K turbines: zero-pad
            pad = K - idx.shape[2]
            idx, mask = np.pad(idx, ((0, 0), (0, 0), (0, pad))), np.pad(mask, ((0, 0), (0, 0), (0, pad)))
        sk, lk = np.take_along_axis(s, idx[:, :, :min(K, self.N)], 2), np.take_along_axis(l, idx[:, :, :min(K, self.N)], 2)
        sk, lk = np.pad(sk, ((0, 0), (0, 0), (0, K - sk.shape[2]))), np.pad(lk, ((0, 0), (0, 0), (0, K - lk.shape[2])))
        feat = np.stack([np.where(mask, sk / R, 0.0), np.where(mask, np.arctan2(lk, sk) / np.pi, 0.0)], -1)
        self.nidx, self.nmask, self.nfeat = idx, mask, feat.reshape(self.B, self.N, 2 * K)
        # nearest downstream turbine -> centre-line heuristic theta_opt (Eq. 15)
        down = (dist > 0) & (s <= -0.5 * D) & (np.abs(l) <= 2 * D) & (dist <= R)
        j = np.argmin(np.where(down, dist, np.inf), axis=2)[..., None]
        has = np.take_along_axis(down, j, 2)[..., 0]
        side = np.where(-np.take_along_axis(l, j, 2)[..., 0] > -1e-3 * D, 1.0, -1.0)   # steer wake away from neighbour
        sd = -np.take_along_axis(s, j, 2)[..., 0] / D
        self.theta_opt = np.where(has, side * np.minimum(15.0, 0.4 * sd), 0.0)
        up = (s > 0.5 * D) & (dist <= R) & (np.abs(l) <= 2 * D)
        self.windward = ~up.any(2)                                # turbines without an upstream neighbour

    def _run(self, yaw):
        self.fi.calculate_wake(yaw_angles=yaw[:, None, :].astype(float))
        P = self.fi.get_turbine_powers()[:, 0, :]
        U = self.fi.turbine_average_velocities[:, 0, :]
        TI = self.fi.get_turbine_TIs()[:, 0, :]
        return P, U, TI

    # ------------------------------------------------------------------ gym-like API
    def reset(self, ws, wd, ti):
        self.set_wind(ws, wd, ti)
        self.yaw, self.pitch = np.zeros((self.B, self.N)), np.zeros((self.B, self.N))
        self.prev_a, self.t = np.zeros((self.B, self.N, 2)), 0
        self.P, self.dP = self.Pg.copy(), np.zeros((self.B, self.N))
        P, self.U, self.TI = self._run(self.yaw)
        return self.obs()

    def obs(self):
        B, N = self.B, self.N
        base = np.stack([self.U / 12, self.yaw / 30, self.pitch / 10, self.TI * 10, self.P / 5e6,
                         self.dP * 10 / 5e6, np.repeat(self.phi_wind[:, None], N, 1)], -1)
        g = np.stack([self.ws / 12, self.phi_wind, np.full(B, self.t / self.T)], -1)
        return dict(obs=np.concatenate([base, self.nfeat], -1).astype(np.float32), nidx=self.nidx,
                    nmask=self.nmask, gctx=g.astype(np.float32))

    def step(self, action, smooth=True):
        e, w = self.cfg["env"], self.w
        a = np.asarray(action, float)
        if smooth:
            a = e["action_ema"] * a + (1 - e["action_ema"]) * self.prev_a
        a = np.clip(a, -self.scale, self.scale)
        yaw = np.clip(self.yaw + a[..., 0], -e["max_yaw"], e["max_yaw"])
        pit = np.clip(self.pitch + a[..., 1], e["pitch_min"], e["pitch_max"])
        a = np.stack([yaw - self.yaw, pit - self.pitch], -1)      # increments actually applied
        self.yaw, self.pitch = yaw, pit
        P, self.U, self.TI = self._run(yaw)
        self.dP, self.P, self.t = P - self.P, P, self.t + 1
        r_pow = w["power_scale"] * (P.sum(1) - self.Pg.sum(1)) / (self.N * self.rated)
        r_load = -w["lambda_load"] * (np.abs(a) / self.scale).sum(-1).mean(1)
        r_wake = w["lambda_wake"] * np.cos(np.radians(yaw - self.theta_opt)).mean(1)
        r_smooth = -w["lambda_smooth"] * (((a - self.prev_a) / self.scale) ** 2).sum(-1).mean(1)
        self.prev_a = a
        r = np.clip(r_pow + r_load + r_wake + r_smooth, -1, 1)
        info = dict(r_power=r_pow, r_load=r_load, r_wake=r_wake, r_smooth=r_smooth, farm=P.sum(1),
                    greedy=self.Pg.sum(1), dyaw=a[..., 0])
        return self.obs(), r, info
