"""Wind-resource models: Weibull speeds, SW-dominant wind rose, curriculum samplers, inflow series."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm

SPEED_BINS = [(3, 5), (5, 8), (8, 11), (11, 15), (15, 25)]


def sample_rose(rng, n, rose):
    """Mixture of von-Mises sectors; kappa=0 -> uniform. Returns meteorological direction [deg]."""
    w = np.array([c[0] for c in rose], float)
    comp = rng.choice(len(rose), size=n, p=w / w.sum())
    out = np.empty(n)
    for i, (_, mu, kappa) in enumerate(rose):
        m = comp == i
        out[m] = rng.uniform(0, 360, m.sum()) if kappa <= 0 else np.degrees(rng.vonmises(np.radians(mu), kappa, m.sum())) % 360
    return out


def rose_histogram(rose, n_sectors=12, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    wd = sample_rose(rng, n, rose)
    idx = (((wd + 180 / n_sectors) % 360) // (360 / n_sectors)).astype(int)
    return np.bincount(idx, minlength=n_sectors) / n * 100.0


def weibull(rng, n, k, lam, lo=3.0, hi=25.0):
    return np.clip(lam * rng.weibull(k, n), lo, hi)


class WindSampler:
    """Draws (ws, wd, ti) for each curriculum phase, the held-out test set and inflow series."""

    def __init__(self, cfg, seed=0):
        self.w, self.cfg = cfg["wind"], cfg
        self.rng = np.random.default_rng(seed)

    def _rose(self, n, rose):
        """Directions in the farm frame: geographic rose direction + layout offset."""
        return (sample_rose(self.rng, n, rose) + self.w.get("layout_offset_deg", 0.0)) % 360

    def sample(self, n, mode="test", year=None):
        r, w = self.rng, self.w
        if mode == "p1":
            ws, wd, ti = r.uniform(7, 9, n), np.full(n, 270.0), np.full(n, 0.08)
        elif mode == "p2":
            ws, wd, ti = r.uniform(5, 12, n), 270 + r.normal(0, w["dir_sigma_p2"], n), np.full(n, 0.08)
        elif mode == "p3":
            ws, wd, ti = r.uniform(5, 12, n), 270 + r.normal(0, w["dir_sigma_p2"], n), r.uniform(*w["ti_train"], n)
        elif mode == "p4":
            ws = weibull(r, n, w["weibull_k"], w["weibull_lambda"], w["ws_min"], w["ws_max"])
            wd, ti = self._rose(n, w["rose"]), r.uniform(*w["ti_train"], n)
        elif mode == "test":
            ws = weibull(r, n, w["weibull_k"], w["weibull_lambda"], w["ws_min"], w["ws_max"])
            wd, ti = self._rose(n, w["rose"]), r.uniform(*w["ti_test"], n)
        elif mode == "inflow":
            return self.inflow_series(n, year)
        else:
            raise ValueError(mode)
        return dict(ws=ws, wd=wd % 360, ti=ti)

    def inflow_series(self, n, year, rho=0.9):
        """Chronological 10-min series: Gaussian-copula AR(1) Weibull speeds, rose-based directions."""
        p = self.cfg["inflow"]["years"][int(year)]
        z = np.zeros(n)
        z[0] = self.rng.normal()
        for t in range(1, n):
            z[t] = rho * z[t - 1] + np.sqrt(1 - rho**2) * self.rng.normal()
        ws = np.clip(p["lam"] * (-np.log1p(-norm.cdf(z).clip(1e-6, 1 - 1e-6))) ** (1 / p["k"]), 3, 25)
        wd = np.empty(n)
        block = 6                                  # direction persists for ~1 h
        for s in range(0, n, block):
            wd[s:s + block] = sample_rose(self.rng, 1, p["rose"])[0]
        wd = (wd + self.w.get("layout_offset_deg", 0.0) + self.rng.normal(0, 2.0, n)) % 360
        ti = np.clip(0.04 + 0.5 / ws + self.rng.normal(0, 0.01, n), 0.03, 0.15)
        return dict(ws=ws, wd=wd, ti=ti)


def load_inflow_csv(path, n=None):
    """CSV columns: ws, wd, ti (10-min means). Use real SCADA / met-mast statistics here."""
    import pandas as pd
    df = pd.read_csv(path)
    df = df.iloc[:n] if n else df
    return dict(ws=df["ws"].to_numpy(float), wd=df["wd"].to_numpy(float) % 360, ti=df["ti"].to_numpy(float))
