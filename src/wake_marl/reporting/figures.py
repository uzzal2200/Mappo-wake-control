"""Results-section figures (3, 7-14). Every function takes plain dict/array data so the same code draws
the paper's reported values and the values of a fresh run."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ..wind import rose_histogram

C = dict(mappo="#1f4e8c", ippo="#4a90d9", td3="#2ca25f", mpc="#6b7280", greedy="#9ca3af", accent="#d9822b")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 130, "savefig.bbox": "tight"})


def _save(fig, outdir, name):
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / f"{name}.png"
    fig.savefig(p)
    fig.savefig(outdir / f"{name}.pdf")
    plt.close(fig)
    return p


def fig3_reward_decomposition(hist, outdir):
    it = [h["it"] for h in hist]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k, c, lab in (("r_power", C["mappo"], "power"), ("r_wake", "#2ca25f", "wake alignment"),
                      ("r_load", C["accent"], "actuator rate"), ("r_smooth", "#8e44ad", "smoothness")):
        ax.plot(it, _smooth([h[k] for h in hist]), color=c, label=lab)
    for i in range(1, len(hist)):
        if hist[i]["phase"] != hist[i - 1]["phase"]:
            ax.axvline(hist[i]["it"], ls="--", c="k", lw=0.7)
            ax.text(hist[i]["it"], ax.get_ylim()[1], f"P{hist[i]['phase']}", ha="left", va="top", fontsize=7)
    ax.set(xlabel="PPO iteration", ylabel="mean reward component", title="Reward decomposition")
    ax.legend(ncol=2, fontsize=7)
    return _save(fig, outdir, "fig3_reward_decomposition")


def fig7_attention(A, outdir, title="Learned attention weights (westerly, 9 m/s)"):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(A, cmap="viridis")
    ax.set(xlabel="source turbine j", ylabel="receiving turbine i", title=title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=r"$\alpha_{ij}$", shrink=0.8)
    return _save(fig, outdir, "fig7_attention")


def fig8_curriculum(histories, outdir, mpc_gain=None, final_gain=None):
    """histories: list (one per seed) of training histories with 'episodes', 'farm', 'val_gain'."""
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(6, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
    h0 = histories[0]
    a0.step([h["episodes"] for h in h0], [h["farm"][0] * h["farm"][1] for h in h0], where="post", color=C["mappo"])
    a0.set(ylabel="N turbines", title="Four-phase curriculum")
    grid = np.linspace(0, max(h[-1]["episodes"] for h in histories), 80)
    curves = []
    for h in histories:
        pts = [(r["episodes"], r["val_gain"]) for r in h if "val_gain" in r]
        if pts:
            curves.append(np.interp(grid, *zip(*pts)))
    if curves:
        m, s = np.mean(curves, 0), np.std(curves, 0)
        a1.plot(grid, m, color=C["mappo"], label="validation AEP gain")
        a1.fill_between(grid, m - s, m + s, color=C["mappo"], alpha=0.2)
    if mpc_gain:
        a1.axhline(mpc_gain, ls="--", c=C["mpc"], label=f"FLORIS-MPC ({mpc_gain:.1f}%)")
    if final_gain:
        a1.axhline(final_gain, ls=":", c=C["accent"], label=f"final MA-PPO ({final_gain:.1f}%)")
    a1.set(xlabel="training episodes", ylabel="AEP gain (%)")
    a1.legend(fontsize=7)
    return _save(fig, outdir, "fig8_curriculum")


def fig9_wind_resource(cfg, outdir):
    w = cfg["wind"]
    hist = rose_histogram(w["rose"], 12)
    fig = plt.figure(figsize=(8.0, 3.4), layout="constrained")
    ax = fig.add_subplot(121, projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.bar(np.radians(np.arange(12) * 30), hist, width=np.radians(26), color=C["mappo"], alpha=0.85)
    ax.set_title("(a) Wind rose (direction wind blows FROM, %)", fontsize=8)
    ax2 = fig.add_subplot(122)
    rng = np.random.default_rng(0)
    ws = np.clip(w["weibull_lambda"] * rng.weibull(w["weibull_k"], 100_000), 0, 25)
    x = np.linspace(0, 25, 300)
    k, lam = w["weibull_k"], w["weibull_lambda"]
    ax2.hist(ws, bins=np.arange(0, 26), density=True, color=C["ippo"], alpha=0.5)
    ax2.plot(x, k / lam * (x / lam) ** (k - 1) * np.exp(-(x / lam) ** k), color=C["mappo"], lw=2, label=f"Weibull k={k}, λ={lam}")
    ax2.axvline(ws.mean(), ls="--", c="r", label=f"mean = {ws.mean():.1f} m/s")
    ax2.set(xlabel="wind speed (m/s)", ylabel="probability density", title="(b) Speed distribution")
    ax2.legend(fontsize=7)
    return _save(fig, outdir, "fig9_wind_resource")


def fig10_directional(sector=None, ti=None, outdir=Path("."), note=""):
    fig = plt.figure(figsize=(7.5 if sector else 4.6, 3.3))
    n = 0
    if sector:
        ax = fig.add_subplot(121, projection="polar"); n += 1
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        th = np.radians(np.append(sector["centers"], sector["centers"][0]))
        for k, c in (("mappo", C["mappo"]), ("ippo", C["ippo"])):
            if k in sector:
                v = np.append(sector[k], sector[k][0]); ax.plot(th, v, color=c, label=k.upper()); ax.fill(th, v, color=c, alpha=0.1)
        ax.set_title("(a) AEP gain (%) by wind direction", fontsize=8); ax.legend(fontsize=7, loc="lower right")
    if ti:
        ax = fig.add_subplot(1, 2 if sector else 1, 2 if sector else 1)
        for k, lab in (("mappo", "MA-PPO"), ("ippo", "IPPO"), ("td3", "TD3")):
            if k in ti:
                ax.plot(ti["ti"], ti[k], "o-", color=C[k], label=lab)
        ax.set(xlabel="turbulence intensity (%)", ylabel="AEP gain (%)", title="(b) AEP gain vs TI" + note)
        ax.legend(fontsize=7)
    return _save(fig, outdir, "fig10_directional")


def _grid_heatmap(ax, G, cmap, title, fmt, vmin=None, vmax=None, center=None):
    G = np.asarray(G)
    norm = matplotlib.colors.TwoSlopeNorm(center, vmin, vmax) if center is not None else None
    im = ax.imshow(G, cmap=cmap, origin="lower", vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm)
    for (r, c), v in np.ndenumerate(G):
        rgba = im.cmap(im.norm(v))
        lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
        ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7, fontweight="bold", color="white" if lum < 0.5 else "black")
    ax.set(xticks=range(G.shape[1]), xticklabels=[f"Col {i + 1}" for i in range(G.shape[1])],
           yticks=range(G.shape[0]), yticklabels=[f"Row {i + 1}" for i in range(G.shape[0])], title=title)
    ax.grid(False)
    return im


def fig11_yaw_heatmap(G, outdir, title="Learned yaw offset (deg), 9 m/s westerly"):
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    im = _grid_heatmap(ax, G, "RdBu_r", title, "{:.1f}°", center=0.0, vmin=min(-1, np.min(G)), vmax=max(1, np.max(G)))
    fig.colorbar(im, ax=ax, shrink=0.8, label="yaw offset (deg)")
    ax.set_xlabel("downstream column (Col 1 = windward)")
    return _save(fig, outdir, "fig11_yaw_heatmap")


def fig12_yai_heatmap(G, outdir):
    G = np.asarray(G)
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
    lim = max(0.25, np.abs(G - 1).max())
    _grid_heatmap(axs[0], np.ones_like(G), "RdBu_r", "(a) Greedy", "{:.2f}", center=1.0, vmin=1 - lim, vmax=1 + lim)
    im = _grid_heatmap(axs[1], G, "RdBu_r", f"(b) MA-PPO (grid mean {G.mean():.3f})", "{:.2f}", center=1.0, vmin=1 - lim, vmax=1 + lim)
    fig.colorbar(im, ax=axs, shrink=0.8, label="relative Yaw Activity Index")
    return _save(fig, outdir, "fig12_yai_heatmap")


def fig13_timeseries(r, outdir):
    t = np.array(r["t"])
    fig, ax = plt.subplots(3, 1, figsize=(7, 6.2), sharex=True)
    for a in ax:
        a.axvspan(20, 30, color=C["accent"], alpha=0.12)
    ax[0].plot(t, r["heading_greedy"], "--", c=C["greedy"], label="greedy T1 heading")
    ax[0].plot(t, r["heading"], c=C["mappo"], label="MA-PPO T1 heading")
    ax[0].plot(t, r["wd"], ":", c="#b04a4a", label="wind direction"); ax[0].set(ylabel="deg", title="(a) T1 nacelle heading vs wind direction")
    ax[1].plot(t, r["p_up_greedy"], "--", c=C["greedy"], label="greedy"); ax[1].plot(t, r["p_up"], c=C["mappo"], label="MA-PPO")
    ax[1].fill_between(t, r["p_up_greedy"], r["p_up"], color=C["mappo"], alpha=0.15)
    ax[1].set(ylabel="MW", title="(b) Power of the three upstream-column turbines")
    ax[2].plot(t, r["travel_greedy"], "--", c=C["greedy"], label="greedy"); ax[2].plot(t, r["travel"], c=C["mappo"], label="MA-PPO")
    ax[2].set(ylabel="cumulative deg", xlabel="time (min)", title="(c) Cumulative T1 actuator travel")
    for a in ax:
        a.legend(fontsize=7, ncol=3)
    return _save(fig, outdir, "fig13_timeseries")


def fig14_scalability(s, outdir):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.4))
    N = s["N"]
    a.plot(N, s["mappo"], "o-", c=C["mappo"], label="MA-PPO")
    if "mappo_sd" in s:
        a.fill_between(N, np.array(s["mappo"]) - s["mappo_sd"], np.array(s["mappo"]) + s["mappo_sd"], color=C["mappo"], alpha=0.2)
    a.plot(N, s["ippo"], "s-", c=C["ippo"], label="IPPO"); a.plot(N, s["mpc"], "^--", c=C["mpc"], label="FLORIS-MPC")
    a.set(xlabel="farm size N", ylabel="AEP gain (%)", title="(a) AEP gain vs farm size", xticks=N); a.legend(fontsize=7, loc="lower right")
    b.semilogy(N, s["ms_mappo"], "o-", c=C["mappo"], label="MA-PPO"); b.semilogy(N, s["ms_ippo"], "s-", c=C["ippo"], label="IPPO")
    b.axhline(1e4, ls="--", c="r", label="10 s control budget")
    b.set(xlabel="farm size N", ylabel="inference time (ms / step)", title="(b) Inference time", xticks=N); b.legend(fontsize=7)
    return _save(fig, outdir, "fig14_scalability")


def _smooth(x, k=5):
    x = np.asarray(x, float)
    return np.convolve(np.pad(x, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid") if len(x) > k else x


def make_all(d, cfg, outdir: Path, tag=""):
    """Draw every figure for which `d` has data; returns {name: path or 'skipped: reason'}."""
    out = {}
    out["fig9"] = fig9_wind_resource(cfg, outdir)
    if d.get("history"):
        out["fig3"] = fig3_reward_decomposition(d["history"], outdir)
    if d.get("histories"):
        out["fig8"] = fig8_curriculum(d["histories"], outdir, d.get("mpc_gain"), d.get("final_gain"))
    if d.get("attention") is not None:
        out["fig7"] = fig7_attention(np.asarray(d["attention"]), outdir)
    if d.get("sector") or d.get("ti_sweep"):
        out["fig10"] = fig10_directional(d.get("sector"), d.get("ti_sweep"), outdir, " (digitised, approx.)" if (d.get("ti_sweep") or {}).get("approx") else "")
    if d.get("yaw_grid") is not None:
        out["fig11"] = fig11_yaw_heatmap(d["yaw_grid"], outdir, d.get("yaw_title", "Learned yaw offset (deg), 9 m/s westerly"))
    if d.get("yai_grid") is not None:
        out["fig12"] = fig12_yai_heatmap(d["yai_grid"], outdir)
    if d.get("timeseries"):
        out["fig13"] = fig13_timeseries(d["timeseries"], outdir)
    if d.get("scalability"):
        out["fig14"] = fig14_scalability(d["scalability"], outdir)
    return out
