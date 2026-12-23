"""Train a single controller and print its test-set metrics.
   python scripts/train.py --method mappo --preset quick --seed 0
   methods: mappo | ippo | mappo_nocur | a2_nocomm | a4_nowake | a5_noload | a6_power | dqn | ddpg | td3
"""
import argparse, json
import _path
from wake_marl.config import load_config, pick_device
from wake_marl import experiments as X

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="mappo")
ap.add_argument("--preset", default="quick", help="paper | quick | smoke | path/to/config.yaml")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/single")
ap.add_argument("--device", default=None)
a = ap.parse_args()

cfg = load_config(a.preset, {"device": a.device} if a.device else None)
out = _path.ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
sets = X.make_sets(cfg)
ref = X.reference(cfg, sets, out)
model = X.train_model(cfg, a.method, a.seed, pick_device(cfg))
if hasattr(model, "save"):
    model.save(out / f"{a.method}_s{a.seed}.pt")
res = X.evaluate_model(cfg, model, ref, sets, extras=False)
t = res["test"]
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items() if k != "bins"}, indent=1))
print(f"FLORIS-MPC reference gain: {ref['mpc']['aep']:.2f}%   inference: {res['infer_ms']:.2f} ms/step")
json.dump(res, open(out / f"{a.method}_s{a.seed}.json", "w"), default=X._J)
