"""Experiment orchestration: train -> evaluate -> per-run JSON -> aggregate into the results-section schema."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
from . import evaluation as ev
from .baselines import FlorisMPC
from .mappo import MAPPO, VARIANTS, Variant
from .offpolicy import OffPolicy
from .stats import significance_vs
from .wind import WindSampler, SPEED_BINS

LABELS = {"greedy": "B1: Greedy", "static": "B2: Static Yaw", "mpc": "B3: FLORIS-MPC", "dqn": "B4: DQN", "ddpg": "B5: DDPG",
          "td3": "B6: TD3", "ippo": "B7: IPPO", "mappo_nocur": "B8: MA-PPO (no cur.)", "mappo": "MA-PPO (Ours)"}
ABLATIONS = [("mappo", "A1: Full MA-PPO", 1, 1, 1, 1), ("a2_nocomm", "A2: No communication", 0, 1, 1, 1),
             ("mappo_nocur", "A3: No curriculum (equal ep.)", 1, 0, 1, 1), ("a4_nowake", "A4: No wake reward", 1, 1, 0, 1),
             ("a5_noload", "A5: No load penalty", 1, 1, 1, 0), ("a6_power", "A6: Pure power reward", 1, 1, 0, 0)]
SENS_GRID = [(0.01, 0.01), (0.01, 0.05), (0.01, 0.10), (0.05, 0.01), (0.05, 0.02), (0.05, 0.05), (0.10, 0.01), (0.10, 0.02), (0.10, 0.05)]
_J = lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else o.tolist() if isinstance(o, np.ndarray) else str(o)


# ----------------------------------------------------------------------------- wind sets & references
def make_sets(cfg, inflow_csv=None):
    S = WindSampler(cfg, 12345)
    n = cfg["eval"]["n_test"]
    q = lambda c: ev.quantize_ti(cfg, c)
    sets = dict(test=q(S.sample(n, "test")), val=q(WindSampler(cfg, 777).sample(cfg["eval"]["n_val"], "test")))
    if inflow_csv:
        from .wind import load_inflow_csv
        sets["inflow"] = load_inflow_csv(inflow_csv, cfg["inflow"]["n_samples"])
    else:
        sets["inflow"] = WindSampler(cfg, 2023).sample(cfg["inflow"]["n_samples"], "inflow", year=2023)
    sets["inflow"] = q(sets["inflow"])
    return sets


def _farm_metrics(cfg, ctrl, cond, rows, cols, rated_total, mpc_res=None):
    res = ev.run_conditions(cfg, ctrl, cond, rows, cols)
    out = dict(aep=ev.gain_pct(res), cf_delta=float((res["P"].sum(1) - res["Pg"].sum(1)).mean() / rated_total),
               power_std=float((res["P"].sum(1) / 1e6).std()), bins=ev.by_speed_bin(res, cond))
    if mpc_res is not None:
        out.update(ev.summarize(cfg, res, mpc_res, cond, rated_total))
    out["yai"] = float(ev.dynamic_travel(cfg, ctrl, cond, rows, cols)[1])
    return out, res


def reference(cfg, sets, outdir: Path, rows=5, cols=5):
    """B1-B3 on the test and inflow sets (cached)."""
    path = outdir / "reference.json"
    if path.exists():
        return json.load(open(path))
    rated = rows * cols * cfg["floris"]["rated_power_mw"] * 1e6
    t0 = time.time()
    mpc = FlorisMPC(cfg, rows, cols)
    yaw_t = mpc.optimise(sets["test"], outdir / "cache")
    yaw_i = mpc.optimise(sets["inflow"], outdir / "cache")
    print(f"[reference] MPC solved {len(yaw_t) + len(yaw_i)} conditions in {time.time() - t0:.0f}s", flush=True)
    mpc_t = ev.run_conditions(cfg, ev.FixedYaw(target=yaw_t), sets["test"], rows, cols)
    ref = {}
    greedy_res = dict(P=mpc_t["Pg"], Pg=mpc_t["Pg"], yaw=np.zeros_like(mpc_t["Pg"]))
    ref["greedy"] = dict(ev.summarize(cfg, greedy_res, mpc_t, sets["test"], rated), aep=0.0, yai=1.0, yaw_rmse=None,
                         power_std=float((mpc_t["Pg"].sum(1) / 1e6).std()), bins=ev.by_speed_bin(greedy_res, sets["test"]))
    ref["static"] = _farm_metrics(cfg, ev.FixedYaw(static_offset=20.0), sets["test"], rows, cols, rated, mpc_t)[0]
    ref["mpc"], _ = _farm_metrics(cfg, ev.FixedYaw(target=yaw_t), sets["test"], rows, cols, rated, mpc_t)
    ref["mpc"].update(rmse_p=0.0, yaw_rmse=0.0)
    ref["inflow"] = dict(mpc=_farm_metrics(cfg, ev.FixedYaw(target=yaw_i), sets["inflow"], rows, cols, rated)[0],
                         greedy_std=float((ev.run_conditions(cfg, ev.Greedy(), sets["inflow"], rows, cols)["Pg"].sum(1) / 1e6).std()))
    ref["mpc_test"] = {k: v.tolist() for k, v in mpc_t.items()}
    json.dump(ref, open(path, "w"), default=_J)
    return ref


# ----------------------------------------------------------------------------- one trained model -> metrics
def train_model(cfg, method, seed, device="cpu", final_farm=None, verbose=True):
    if isinstance(method, Variant) or method in VARIANTS:
        m = MAPPO(cfg, method, seed, device, verbose)
    else:
        m = OffPolicy(cfg, method, seed, device, verbose)
    t0 = time.time()
    m.train(final_farm=final_farm)
    m.train_seconds = time.time() - t0
    return m


def sweeps(cfg, ctrl, rows, cols):
    ev_, S = cfg["eval"], WindSampler(cfg, 4242)
    centers = np.arange(12) * 30.0
    sec = []
    for c in centers:
        k = S.sample(ev_["n_per_sector"], "p4")
        k["wd"] = (c + S.rng.uniform(-10, 10, len(k["wd"]))) % 360
        sec.append(ev.gain_pct(ev.run_conditions(cfg, ctrl, k, rows, cols)))
    tis, ti_gain = list(range(3, 16, 2)), []
    for t in tis:
        k = S.sample(ev_["n_per_ti"], "test")
        k["ti"] = np.full(len(k["ws"]), t / 100)
        ti_gain.append(ev.gain_pct(ev.run_conditions(cfg, ctrl, k, rows, cols)))
    return dict(sector=dict(centers=centers.tolist(), gain=sec), ti=dict(ti=tis, gain=ti_gain))


def column_analysis(cfg, ctrl, rows, cols):
    cond = dict(ws=np.full(cfg["eval"]["dyn_envs"], 9.0), wd=np.full(cfg["eval"]["dyn_envs"], 270.0), ti=np.full(cfg["eval"]["dyn_envs"], 0.08))
    res = ev.run_conditions(cfg, ctrl, cond, rows, cols)
    shape = lambda a: a[0].reshape(rows, cols)
    tr, _ = ev.dynamic_travel(cfg, ctrl, cond, rows, cols)
    return dict(greedy_col=(shape(res["Pg"]).sum(0) / 1e6).tolist(), ctrl_col=(shape(res["P"]).sum(0) / 1e6).tolist(),
                yaw_grid=shape(res["yaw"]).tolist(), yai_grid=tr.reshape(rows, cols).tolist())


def evaluate_model(cfg, model, ref, sets, extras=False, val_only=False, rows=5, cols=5):
    ctrl, rated = model.controller(), rows * cols * cfg["floris"]["rated_power_mw"] * 1e6
    if val_only:
        m, _ = _farm_metrics(cfg, ctrl, sets["val"], rows, cols, rated)
        return dict(val=dict(aep=m["aep"], yai=m["yai"]))
    mpc_t = {k: np.array(v) for k, v in ref["mpc_test"].items()}
    out = dict(test=_farm_metrics(cfg, ctrl, sets["test"], rows, cols, rated, mpc_t)[0],
               inflow=_farm_metrics(cfg, ctrl, sets["inflow"], rows, cols, rated)[0],
               infer_ms=ev.inference_ms(ctrl, cfg, rows, cols), train_s=getattr(model, "train_seconds", None))
    hist = [h for h in model.history if "val_gain" in h]
    if hist:
        fin = hist[-1]["val_gain"]
        reach = [h["episodes"] for h in hist if abs(h["val_gain"] - fin) <= 0.5]
        out["conv_k"] = (reach[0] if reach else hist[-1]["episodes"]) / 1000
    if extras:
        out["sweeps"], out["columns"] = sweeps(cfg, ctrl, rows, cols), column_analysis(cfg, ctrl, rows, cols)
        if isinstance(model, MAPPO) and model.comm is not None and model.v.name == "mappo":
            out["timeseries"] = ev.timeseries(cfg, ctrl, rows, cols)
            env = ev.get_env(cfg, rows, cols, cfg["eval"]["dyn_envs"])
            o = env.reset([9.0] * env.B, [270.0] * env.B, 0.08)
            alpha = model.attention(o)[0]
            A = np.zeros((env.N, env.N))
            for i in range(env.N):
                for k in range(env.K):
                    A[i, o["nidx"][0, i, k]] += alpha[i, k]
            out["attention"] = A
    return out


# ----------------------------------------------------------------------------- driver
def run_all(cfg, outdir: Path, experiments, seeds, device="cpu", methods=None, inflow_csv=None, scal_mode="transfer"):
    outdir = Path(outdir)
    (outdir / "runs").mkdir(parents=True, exist_ok=True)
    (outdir / "ckpt").mkdir(exist_ok=True)
    sets = make_sets(cfg, inflow_csv)
    ref = reference(cfg, sets, outdir)

    def job(exp, key, method, seed, extras=False, val_only=False, farm=None, tag=None):
        f = outdir / "runs" / f"{exp}__{tag or key}__s{seed}.json"
        if f.exists():
            return json.load(open(f))
        print(f"=== {exp} / {key} / seed {seed}", flush=True)
        m = train_model(cfg, method, seed, device, final_farm=farm)
        if hasattr(m, "save"):
            m.save(outdir / "ckpt" / f"{key}_s{seed}.pt")
        rec = dict(exp=exp, method=key, seed=seed, preset=cfg["preset"], history=m.history,
                   **evaluate_model(cfg, m, ref, sets, extras, val_only))
        json.dump(rec, open(f, "w"), default=_J)
        return rec

    S = range(seeds)
    if "main" in experiments:
        for key in (methods or cfg["methods"]):
            for s in S:
                job("main", key, key, s, extras=key in ("mappo", "ippo", "td3"))
    if "ablation" in experiments:
        for key, *_ in ABLATIONS[1:]:
            for s in S:
                job("main" if key == "mappo_nocur" else "ablation", key, key, s)
    if "sensitivity" in experiments:
        for lL, lS in SENS_GRID:
            v = Variant(f"sens_{lL}_{lS}", reward=dict(lambda_load=lL, lambda_smooth=lS))
            for s in S:
                job("sens", f"{lL}_{lS}", v, s, val_only=True)
    if "scalability" in experiments:
        scalability(cfg, outdir, sets, ref, seeds, device, scal_mode)
    return aggregate(cfg, outdir, seeds)


def scalability(cfg, outdir, sets, ref, seeds, device, mode):
    """MA-PPO and IPPO on N = 9..49 turbines. 'transfer': evaluate the 25-turbine checkpoints zero-shot (the actor,
    attention module and mean-pooled critic are size-agnostic). 'retrain': train from scratch at every N."""
    out = {}
    for N in cfg["eval"]["scal_sizes"]:
        side = int(round(np.sqrt(N)))
        c2 = {**cfg, "eval": {**cfg["eval"], "n_test": cfg["eval"]["n_scal"]}}
        cond = ev.quantize_ti(cfg, WindSampler(cfg, 31337).sample(cfg["eval"]["n_scal"], "test"))
        f = outdir / "runs" / f"scal__N{N}.json"
        if f.exists():
            out[N] = json.load(open(f)); continue
        rated = N * cfg["floris"]["rated_power_mw"] * 1e6
        mpc = FlorisMPC(cfg, side, side)
        yaw = mpc.optimise(cond, outdir / "cache")
        mpc_gain = ev.gain_pct(ev.run_conditions(cfg, ev.FixedYaw(target=yaw), cond, side, side))
        rec = dict(N=N, mpc=mpc_gain)
        for key in ("mappo", "ippo"):
            gains, ms = [], []
            for s in range(seeds):
                if mode == "retrain":
                    m = train_model(cfg, key, s, device, final_farm=(side, side), verbose=False)
                else:
                    m = MAPPO(cfg, key, s, device, verbose=False)
                    ck = outdir / "ckpt" / f"{key}_s{s}.pt"
                    m.load(ck) if ck.exists() else m.train()
                ctrl = m.controller()
                gains.append(ev.gain_pct(ev.run_conditions(cfg, ctrl, cond, side, side)))
                ms.append(ev.inference_ms(ctrl, cfg, side, side))
            rec[key], rec[key + "_ms"] = gains, float(np.mean(ms))
        json.dump(rec, open(f, "w"), default=_J)
        out[N] = rec
    return out


# ----------------------------------------------------------------------------- aggregation
def _runs(outdir, exp, key):
    return [json.load(open(f)) for f in sorted((Path(outdir) / "runs").glob(f"{exp}__{key}__s*.json"))]


def _ms(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else None) if xs else (None, None)


def aggregate(cfg, outdir, seeds):
    outdir, ref = Path(outdir), json.load(open(Path(outdir) / "reference.json"))
    d = dict(meta=dict(source="run", preset=cfg["preset"], seeds=seeds,
                       note="Computed by this code; numbers depend on the preset's training budget."))
    rows, per_seed = [], {}
    for key in ("greedy", "static", "mpc"):
        r = ref[key]
        rows.append(dict(id=key, method=LABELS[key], aep=r["aep"], aep_aligned=r.get("aep_aligned"), rmse_p=r["rmse_p"], yaw_rmse=r.get("yaw_rmse"), yai=r["yai"]))
    for key in cfg["methods"]:
        rs = _runs(outdir, "main", key)
        if not rs:
            continue
        a, sd = _ms([r["test"]["aep"] for r in rs])
        per_seed[key] = [r["test"]["aep"] for r in rs]
        rows.append(dict(id=key, method=LABELS[key], aep=a, aep_sd=sd, rmse_p=_ms([r["test"]["rmse_p"] for r in rs])[0],
                         yaw_rmse=_ms([r["test"]["yaw_rmse"] for r in rs])[0], aep_aligned=_ms([r["test"]["aep_aligned"] for r in rs])[0], yai=_ms([r["test"]["yai"] for r in rs])[0],
                         conv=_ms([r.get("conv_k") for r in rs])[0]))
    if "ippo" in per_seed:
        sig = significance_vs(per_seed, "ippo")
        for r in rows:
            r["sig"] = bool(sig.get(r["id"], (0, 1, False))[2])
        d["significance_vs_ippo"] = {k: dict(p=v[0], p_adj=v[1]) for k, v in sig.items()}
    d["main"] = rows
    # ablation
    ab = []
    for key, name, comm, cur, wake, load in ABLATIONS:
        rs = _runs(outdir, "main" if key in ("mappo", "mappo_nocur") else "ablation", key)
        if rs:
            a, sd = _ms([r["test"]["aep"] for r in rs])
            ab.append(dict(name=name, comm=comm, cur=cur, wake=wake, load=load, aep=a, aep_sd=sd, yai=_ms([r["test"]["yai"] for r in rs])[0]))
    d["ablation"] = ab
    # sensitivity
    sens = []
    for lL, lS in SENS_GRID:
        rs = _runs(outdir, "sens", f"{lL}_{lS}")
        if rs:
            sens.append([lL, lS, cfg["reward"]["lambda_wake"], _ms([r["val"]["aep"] for r in rs])[0], _ms([r["val"]["yai"] for r in rs])[0]])
    d["sensitivity"] = sens
    # wind bins
    mp, ip, td = (_runs(outdir, "main", k) for k in ("mappo", "ippo", "td3"))
    if mp:
        bins = ref["greedy"]["bins"]
        mean_bin = lambda rs: [float(np.mean([r["test"]["bins"][i]["gain"] for r in rs])) if rs else float("nan") for i in range(len(bins))]
        d["wind_bins"] = dict(bins=[b["bin"] for b in bins], weight=[b["weight"] for b in bins], greedy=[0.0] * len(bins),
                              td3=mean_bin(td), ippo=mean_bin(ip), mappo=mean_bin(mp),
                              overall={k: float(np.mean([r["test"]["aep"] for r in rs])) if rs else float("nan") for k, rs in (("td3", td), ("ippo", ip), ("mappo", mp))})
        # per column, heatmaps, sweeps
        cols = [r["columns"] for r in mp if "columns" in r]
        gc, cc = np.mean([c["greedy_col"] for c in cols], 0), np.mean([c["ctrl_col"] for c in cols], 0)
        yg = np.mean([c["yaw_grid"] for c in cols], 0)
        names = ["Col 1 (windward)"] + [f"Col {i + 1}" for i in range(1, len(gc) - 1)] + [f"Col {len(gc)} (leeward)"]
        d["per_column"] = [dict(col=n, greedy=float(g), mappo=float(c), yaw=float(y)) for n, g, c, y in zip(names, gc, cc, yg.mean(0))]
        d["yaw_grid"], d["yai_grid"] = yg.tolist(), np.mean([c["yai_grid"] for c in cols], 0).tolist()
        sw = {k: [r["sweeps"] for r in rs if "sweeps" in r] for k, rs in (("mappo", mp), ("ippo", ip), ("td3", td))}
        d["sector"] = dict(centers=sw["mappo"][0]["sector"]["centers"], **{k: np.mean([s["sector"]["gain"] for s in v], 0).tolist() for k, v in sw.items() if v})
        d["ti_sweep"] = dict(ti=sw["mappo"][0]["ti"]["ti"], **{k: np.mean([s["ti"]["gain"] for s in v], 0).tolist() for k, v in sw.items() if v})
        d["history"], d["histories"] = mp[0]["history"], [r["history"] for r in mp]
        d["mpc_gain"], d["final_gain"] = ref["mpc"]["aep"], d["main"][-1]["aep"] if d["main"][-1]["id"] == "mappo" else None
        if "timeseries" in mp[0]:
            d["timeseries"] = mp[0]["timeseries"]
        if "attention" in mp[0]:
            d["attention"] = mp[0]["attention"]
        # inflow table
        f2 = lambda m, sd=None, nd=1: f"{m:.{nd}f}" + (f"±{sd:.{nd}f}" if sd is not None else "")
        sg = lambda v: f"{v:+.3f}"
        col = lambda rs, k: _ms([r["inflow"][k] for r in rs])
        mi = ref["inflow"]["mpc"]
        d["inflow"] = dict(metrics=["AEP Gain (%)", "Power variability (std MW)", "Yaw Activity Index", "Capacity factor delta"],
            Greedy=["0.0", f2(ref["inflow"]["greedy_std"]), "1.00", "0.000"],
            **{"FLORIS-MPC": [f2(mi["aep"]), f2(mi["power_std"]), f2(mi["yai"], nd=2), sg(mi["cf_delta"])]},
            IPPO=[f2(*col(ip, "aep")), f2(col(ip, "power_std")[0]), f2(col(ip, "yai")[0], nd=2), sg(col(ip, "cf_delta")[0])] if ip else [""] * 4,
            **{"MA-PPO (inflow)": [f2(*col(mp, "aep")), f2(col(mp, "power_std")[0]), f2(col(mp, "yai")[0], nd=2), sg(col(mp, "cf_delta")[0])],
               "MA-PPO (Weibull sim.)": [f2(*_ms([r["test"]["aep"] for r in mp])), f2(_ms([r["test"]["power_std"] for r in mp])[0]),
                                          f2(_ms([r["test"]["yai"] for r in mp])[0], nd=2), sg(_ms([r["test"]["cf_delta"] for r in mp])[0])]})
        d["econ_inflow_gain"], d["econ_sim_gain"] = col(mp, "aep")[0], _ms([r["test"]["aep"] for r in mp])[0]
    # scalability
    sc = [json.load(open(f)) for f in sorted((outdir / "runs").glob("scal__N*.json"), key=lambda p: int(p.stem.split("N")[-1]))]
    if sc:
        d["scalability"] = dict(approx=False, N=[s["N"] for s in sc], mappo=[float(np.mean(s["mappo"])) for s in sc],
                                mappo_sd=float(np.mean([np.std(s["mappo"]) for s in sc])), ippo=[float(np.mean(s["ippo"])) for s in sc],
                                mpc=[s["mpc"] for s in sc], ms_mappo=[s["mappo_ms"] for s in sc], ms_ippo=[s["ippo_ms"] for s in sc])
    json.dump(d, open(outdir / "results.json", "w"), default=_J, indent=1)
    return d
