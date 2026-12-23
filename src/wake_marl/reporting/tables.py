"""Build every results-section table (2, 6-11) from a results dict and write CSV / Markdown / LaTeX."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

NPV_ANNUITY = lambda r, n: (1 - (1 + r) ** -n) / r


def pm(m, sd=None, nd=1):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return ""
    return f"{m:.{nd}f}" if sd is None or (isinstance(sd, float) and np.isnan(sd)) else f"{m:.{nd}f}±{sd:.{nd}f}"


def _fmt(v, nd=2):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{nd}f}" if isinstance(v, (int, float, np.floating)) else str(v))


# ----------------------------------------------------------------------------- tables
def table_main(d):
    rows = []
    for r in d["main"]:
        sig = "*" if r.get("sig") else ""
        rows.append({"Method": r["method"] + sig, "AEP Gain (%)": pm(r["aep"], r.get("aep_sd")),
                     "RMSE_P (MW)": _fmt(r.get("rmse_p")), "Yaw RMSE (deg)": _fmt(r.get("yaw_rmse"), 1),
                     "Yaw Act. Idx.": _fmt(r.get("yai")), "Conv. (k ep.)": _fmt(r.get("conv"), 0)})
    df = pd.DataFrame(rows)
    if any(r.get("aep_aligned") is not None for r in d["main"]):         # extra column produced by `run` results only
        df.insert(2, "AEP Gain, aligned sectors (%)", [_fmt(r.get("aep_aligned"), 1) for r in d["main"]])
    return df


def table_sensitivity(d):
    return pd.DataFrame([dict(zip(["lambda_L", "lambda_S", "lambda_W", "Val. AEP (%)", "YAI"], r)) for r in d["sensitivity"]])


def table_wind_bins(d):
    w = d["wind_bins"]
    df = pd.DataFrame({"Wind speed (m/s)": w["bins"], "Weight (%)": w["weight"], "Greedy": w["greedy"],
                       "TD3": w["td3"], "IPPO": w["ippo"], "MA-PPO": w["mappo"]})
    wt = np.array(w["weight"]) / 100
    df.loc[len(df)] = ["Weighted sum", 100.0, 0.0, *(float(wt @ np.array(w[k])) for k in ("td3", "ippo", "mappo"))]
    df.loc[len(df)] = ["Overall (reported)", 100.0, 0.0, *(w["overall"][k] for k in ("td3", "ippo", "mappo"))]
    return df.round(2)


def table_ablation(d):
    ck = lambda b: "yes" if b else "no"
    return pd.DataFrame([{"Variant": r["name"], "Comm.": ck(r["comm"]), "Curriculum": ck(r["cur"]), "Wake r": ck(r["wake"]),
                          "Load r": ck(r["load"]), "AEP Gain (%)": pm(r["aep"], r.get("aep_sd")), "Yaw Act. Idx.": _fmt(r["yai"])}
                         for r in d["ablation"]])


def table_per_column(d):
    rows = [{"Column": c["col"], "Greedy (MW)": c["greedy"], "MA-PPO (MW)": c["mappo"], "Gain (MW)": c["mappo"] - c["greedy"],
             "Mean yaw offset (deg)": c["yaw"]} for c in d["per_column"]]
    g, m = sum(c["greedy"] for c in d["per_column"]), sum(c["mappo"] for c in d["per_column"])
    rows.append({"Column": "Total", "Greedy (MW)": g, "MA-PPO (MW)": m, "Gain (MW)": m - g, "Mean yaw offset (deg)": np.nan})
    df = pd.DataFrame(rows).round(2)
    df["Gain (%)"] = (100 * df["Gain (MW)"] / df["Greedy (MW)"]).round(1)
    return df


def table_inflow(d):
    i = d["inflow"]
    cols = ["Greedy", "FLORIS-MPC", "IPPO", "MA-PPO (inflow)", "MA-PPO (Weibull sim.)"]
    return pd.DataFrame({"Metric": i["metrics"], **{c: i[c] for c in cols}})


def economics(gains=(3.5, 5.2, 9.4), names=("Low (field-inspired)", "Medium (2023 inflow)", "High (sim. upper)"),
              cap_gw=1.0, cf=0.45, price=60.0, years=25, rate=0.05):
    base = cap_gw * 1000 * cf * 8760 / 1000          # GWh/yr
    rows = []
    for n, g in zip(names, gains):
        gwh = base * g / 100
        meur = gwh * price / 1000
        rows.append({"Scenario": n, "AEP gain (%)": g, "GWh/yr": round(gwh), "GBP M/yr": round(meur, 1),
                     "NPV (GBP M)": round(meur * NPV_ANNUITY(rate, years))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- writers
def to_markdown(df, floatfmt=None):
    cols = list(df.columns)
    body = [[_fmt(v, 2) if isinstance(v, (float, np.floating)) else str(v) for v in row] for row in df.itertuples(index=False)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in body])


def to_latex(df, caption, label):
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$").replace("&", r"\&")
    body = [[esc(_fmt(v, 2) if isinstance(v, (float, np.floating)) else v) for v in r] for r in df.itertuples(index=False)]
    out = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
           r"\begin{tabular}{" + "l" + "c" * (len(df.columns) - 1) + "}", r"\toprule",
           " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in body] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


TABLES = {"table2_sensitivity": ("Reward-weight sensitivity (validation set)", table_sensitivity),
          "table6_main": ("Performance on the held-out 5x5 test set", table_main),
          "table7_wind_bins": ("AEP gain (%) by wind-speed bin", table_wind_bins),
          "table8_ablation": ("Ablation study", table_ablation),
          "table9_per_column": ("Per-column power at 9 m/s westerly", table_per_column),
          "table10_inflow": ("Inflow-reweighted counterfactual evaluation", table_inflow)}


def write_all(d, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    written = {}
    items = [(k, v[0], v[1]) for k, v in TABLES.items() if _has(d, k)] + [("table11_economics", "Illustrative economics (1 GW farm)",
              lambda dd: economics(gains=(3.5, dd.get("econ_inflow_gain", 5.2), dd.get("econ_sim_gain", 9.4))))]
    for name, cap, fn in items:
        df = fn(d)
        df.to_csv(outdir / f"{name}.csv", index=False)
        (outdir / f"{name}.md").write_text(f"**{cap}**\n\n" + to_markdown(df) + "\n")
        (outdir / f"{name}.tex").write_text(to_latex(df, cap, "tab:" + name) + "\n")
        written[name] = df
    return written


def _has(d, name):
    key = {"table2_sensitivity": "sensitivity", "table6_main": "main", "table7_wind_bins": "wind_bins", "table8_ablation": "ablation",
           "table9_per_column": "per_column", "table10_inflow": "inflow"}[name]
    return bool(d.get(key))
