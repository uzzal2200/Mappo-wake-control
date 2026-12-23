"""Rule-based baselines: B1 greedy, B2 static yaw, B3 FLORIS-MPC (sequential SLSQP, steady-state upper bound)."""
from __future__ import annotations
import copy
import hashlib
import numpy as np
import yaml
from scipy.optimize import minimize
from floris.tools import FlorisInterface
from .config import ROOT
from .env import build_layout
from .evaluation import Greedy, FixedYaw


def greedy(): return Greedy()
def static_yaw(offset=20.0): return FixedYaw(static_offset=offset)


class FlorisMPC:
    """Per wind condition: maximise farm power over all yaw angles with SLSQP. Finite-difference gradients are
    evaluated in ONE batched FLORIS call (N+1 perturbed copies), which makes the optimiser ~N x faster."""

    def __init__(self, cfg, rows, cols, h=1.0):
        f = cfg["floris"]
        fl = yaml.safe_load(open(ROOT / f["config"]))
        fl["solver"]["turbine_grid_points"] = f["grid_points_eval"]
        self.fi, self.N, self.h, self.lim = FlorisInterface(copy.deepcopy(fl)), rows * cols, h, cfg["env"]["max_yaw"]
        x, y = build_layout(rows, cols, f["spacing_D"] * f["rotor_D"])
        self.fi.reinitialize(layout_x=x, layout_y=y)
        self.maxiter, self.rows, self.cols = cfg["eval"]["mpc_maxiter"], rows, cols

    def _optimise(self, ws, wd, ti):
        N, h = self.N, self.h
        self.fi.reinitialize(wind_speeds=np.full(N + 1, ws), wind_directions=np.full(N + 1, wd),
                             turbulence_intensity=float(ti), time_series=True)
        cache = {}

        def fg(y):
            k = y.tobytes()
            if k not in cache:
                Y = np.tile(y, (N + 1, 1))
                Y[1:] += h * np.eye(N)
                self.fi.calculate_wake(yaw_angles=Y[:, None, :])
                P = self.fi.get_turbine_powers()[:, 0, :].sum(1) / 1e6
                cache[k] = (-P[0], -(P[1:] - P[0]) / h)
            return cache[k]

        # dP/dyaw = 0 at yaw = 0 by symmetry, so start off that point; try both yaw signs (off-axis flow favours one side)
        best, f0 = np.zeros(N), fg(np.zeros(N))[0]
        for x0 in (8.0, -8.0):
            res = minimize(lambda y: fg(y)[0], np.full(N, x0), jac=lambda y: fg(y)[1], method="SLSQP",
                           bounds=[(-self.lim, self.lim)] * N, options=dict(maxiter=self.maxiter, ftol=1e-6))
            if fg(res.x)[0] < min(f0, fg(best)[0]):
                best = res.x
        return best

    def optimise(self, cond, cache_dir=None):
        key = hashlib.md5(b"".join(np.asarray(cond[k], float).tobytes() for k in ("ws", "wd", "ti")) +
                          f"{self.rows}x{self.cols}-{self.maxiter}".encode()).hexdigest()[:12]
        path = None if cache_dir is None else cache_dir / f"mpc_{key}.npy"
        if path is not None and path.exists():
            return np.load(path)
        yaw = np.stack([self._optimise(cond["ws"][i], cond["wd"][i], cond["ti"][i]) for i in range(len(cond["ws"]))])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, yaw)
        return yaw
