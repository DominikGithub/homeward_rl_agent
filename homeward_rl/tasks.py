"""Which environment and which algorithm a config uses (`task:` in the config file)."""
from __future__ import annotations

from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO

from .econ_env import HomewardEconomyEnv
from .env import HomewardFlightEnv

TASKS = {
    # flying: continuous physics, every action always possible → plain PPO
    "flight": (HomewardFlightEnv, PPO),
    # economy: macro actions, most of them impossible at any moment → PPO with action masking
    "economy": (HomewardEconomyEnv, MaskablePPO),
}


def task_of(cfg: dict) -> str:
    t = cfg.get("task", "flight")
    if t not in TASKS:
        raise ValueError(f"unknown task {t!r}: use one of {list(TASKS)}")
    return t


def make_env(cfg: dict, url: str | None = None, visible: bool = False):
    env_cls, _ = TASKS[task_of(cfg)]
    return env_cls(cfg["env"], url=url, visible=visible)


def algo(cfg: dict):
    return TASKS[task_of(cfg)][1]
