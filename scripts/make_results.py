"""Turn a results dict into the paper's tables (CSV/MD/LaTeX) and figures (PNG/PDF).
   python scripts/make_results.py --source paper                  # values reported in the manuscript
   python scripts/make_results.py --source run --run-dir results/run_quick   # values produced by your own run
"""
import argparse, json
import _path
from wake_marl.config import load_config
from wake_marl.reporting import tables, figures

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["paper", "run"], default="paper")
ap.add_argument("--run-dir", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()

cfg = load_config("paper")
if a.source == "paper":
    d, out = json.load(open(_path.ROOT / "results/paper_reference.json")), _path.ROOT / (a.out or "results/paper_reference")
    d["yaw_grid"] = [d["yaw_grid_cols"]] * 5                      # column means only; per-turbine values are not tabulated in the paper
    d["yaw_title"] = "Yaw offset (deg): Table 9 column means"
    d["ti_sweep"], d["scalability"] = d["ti_sweep"], d["scalability"]
else:
    run = _path.ROOT / a.run_dir
    d, out = json.load(open(run / "results.json")), _path.ROOT / (a.out or str(run / "report"))
dfs = tables.write_all(d, out / "tables")
figs = figures.make_all(d, cfg, out / "figures")
print(f"{len(dfs)} tables -> {out / 'tables'}\n{len(figs)} figures -> {out / 'figures'}")
for k, v in figs.items():
    print("  ", k, v.name)
