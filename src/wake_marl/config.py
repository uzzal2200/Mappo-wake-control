"""YAML configuration loading with preset overrides (paper < quick < smoke)."""
from __future__ import annotations
import copy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(preset: str = "quick", overrides: dict | None = None) -> dict:
    """preset: 'paper' (default.yaml only), 'quick', 'smoke' or a path to a YAML file."""
    cfg = yaml.safe_load(open(ROOT / "configs" / "default.yaml"))
    if preset != "paper":
        p = Path(preset) if preset.endswith(".yaml") else ROOT / "configs" / f"{preset}.yaml"
        cfg = _merge(cfg, yaml.safe_load(open(p)))
    if overrides:
        cfg = _merge(cfg, overrides)
    cfg["preset"] = preset
    return cfg


def pick_device(cfg: dict):
    import torch
    d = cfg.get("device", "auto")
    return torch.device("cuda" if d == "auto" and torch.cuda.is_available() else "cpu" if d == "auto" else d)
