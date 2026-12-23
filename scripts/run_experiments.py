"""Run the experiments behind the results section and aggregate them into results/<out>/results.json.
   python scripts/run_experiments.py --preset quick --experiments main ablation sensitivity scalability
"""
import argparse
import _path
from wake_marl.config import load_config, pick_device
from wake_marl import experiments as X

ap = argparse.ArgumentParser()
ap.add_argument("--preset", default="quick")
ap.add_argument("--experiments", nargs="+", default=["main"], choices=["main", "ablation", "sensitivity", "scalability"])
ap.add_argument("--methods", nargs="+", default=None, help="subset of: dqn ddpg td3 ippo mappo_nocur mappo")
ap.add_argument("--seeds", type=int, default=None, help="number of seeds (default: preset n_seeds)")
ap.add_argument("--out", default=None, help="output folder (default results/run_<preset>)")
ap.add_argument("--device", default=None)
ap.add_argument("--inflow-csv", default=None, help="CSV with columns ws,wd,ti (10-min means) replacing the synthetic 2023 series")
ap.add_argument("--scal-mode", default="transfer", choices=["transfer", "retrain"])
a = ap.parse_args()

cfg = load_config(a.preset, {"device": a.device} if a.device else None)
out = _path.ROOT / (a.out or f"results/run_{a.preset}")
X.run_all(cfg, out, a.experiments, a.seeds or cfg["n_seeds"], pick_device(cfg), a.methods, a.inflow_csv, a.scal_mode)
print(f"\nDone. Aggregated results: {out / 'results.json'}\nNext: python scripts/make_results.py --source run --run-dir {out}")
