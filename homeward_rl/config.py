"""Load a run config: PPO defaults (configs/_ppo_defaults.yaml) overlaid with a task file."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists() and (CONFIGS / path).exists():
        path = CONFIGS / path
    defaults = yaml.safe_load((CONFIGS / "_ppo_defaults.yaml").read_text())
    cfg = _merge(defaults, yaml.safe_load(path.read_text()))
    cfg.setdefault("env", {})
    for k in ("near_dist",):
        if k in cfg["env"]:
            cfg["env"][k] = tuple(cfg["env"][k])
    cfg["name"] = path.stem
    return cfg
