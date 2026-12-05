"""Speed check: how fast one browser steps the game, and how long a PPO update takes on CPU vs GPU.

    uv run python tools/bench.py            # headless + PPO update
    uv run python tools/bench.py --headed   # also a visible, GPU-rendered window
"""
import argparse
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from homeward_rl.browser import GameBrowser
from homeward_rl.env import HomewardFlightEnv


def browser_speed(headless: bool, render: bool, steps: int = 300) -> float:
    b = GameBrowser(headless=headless, render=render)
    b.reset(seed=1, start="mirr", target="tovan", t0=100, fuel=100)
    t0, n = time.perf_counter(), 0
    for i in range(steps):
        s = b.step({"thrust": 0, "turn": i % 3, "borrow": 0, "land": 0}, 4, "tovan")
        n += 1
        if s["mode"] != "flight":
            b.reset(seed=i, start="mirr", target="tovan", t0=100, fuel=100)
    sps = n / (time.perf_counter() - t0)
    errs = b.errors()
    b.close()
    if errs:
        print("  page errors:", errs)
    return sps


def update_time(device: str) -> float:
    env = HomewardFlightEnv({"spawn": "near"})
    model = PPO("MlpPolicy", env, device=device, n_steps=2048 * 8, verbose=0)  # one rollout of 8 envs × 2048
    model.set_logger(configure(None, []))
    buf = model.rollout_buffer
    buf.reset()
    obs_dim = env.observation_space.shape[0]
    for _ in range(buf.buffer_size):    # fill the buffer with fake data: we only time the gradient steps
        buf.add(np.random.randn(1, obs_dim).astype(np.float32), np.zeros((1, 4)), np.zeros(1), np.zeros(1, dtype=bool),
                torch.zeros(1), torch.zeros(1))
    buf.compute_returns_and_advantage(torch.zeros(1), np.zeros(1, dtype=bool))
    t0 = time.perf_counter()
    model.train()
    if device == "cuda":
        torch.cuda.synchronize()
    env.close()
    return time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--headed", action="store_true")
    a = ap.parse_args()
    print(f"headless, no drawing (training worker): {browser_speed(True, False):6.0f} steps/s")
    print(f"headless, software drawing:             {browser_speed(True, True, 100):6.0f} steps/s")
    if a.headed:
        print(f"visible window, GPU drawing (--watch):  {browser_speed(False, True):6.0f} steps/s")
    print(f"PPO update (16,384 steps, 10 epochs) on cpu:  {update_time('cpu'):5.1f} s")
    if torch.cuda.is_available():
        print(f"PPO update (16,384 steps, 10 epochs) on cuda: {update_time('cuda'):5.1f} s")
