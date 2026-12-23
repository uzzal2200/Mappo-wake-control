"""Fast sanity tests: python -m pytest -q tests   (a few minutes on CPU)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from wake_marl.config import load_config
from wake_marl.env import WakeFarmEnv
from wake_marl.wind import WindSampler
from wake_marl.stats import holm_bonferroni
from wake_marl.reporting.tables import economics

CFG = load_config("smoke")


def test_env_shapes_and_greedy_reward():
    env = WakeFarmEnv(CFG, 5, 5, 4)
    o = env.reset(**{k: v for k, v in WindSampler(CFG, 0).sample(4, "p1").items()})
    assert o["obs"].shape == (4, 25, 15) and o["nidx"].shape == (4, 25, 4)
    _, r, info = env.step(np.zeros((4, 25, 2)), smooth=False)
    assert np.allclose(info["r_power"], 0.0, atol=1e-9)           # zero action == greedy


def test_yaw_steering_helps_aligned_flow():
    env = WakeFarmEnv(CFG, 5, 5, 2)
    env.reset(ws=[9, 9], wd=[270, 270], ti=0.08)
    for _ in range(8):
        a = np.zeros((2, 25, 2)); a[:, :20, 0] = 3.0              # steer all but the last column
        _, _, info = env.step(a, smooth=False)
    assert (info["farm"] > info["greedy"]).all()


def test_holm():
    adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.5})
    assert adj["a"] == 0.03 and adj["b"] <= 0.08 and adj["c"] <= 1.0


def test_economics_matches_paper():
    e = economics()
    assert list(e["GWh/yr"][:2]) == [138, 205] and list(e["NPV (GBP M)"]) == [117, 173, 313]
