"""Watch a trained agent fly (visible browser), or measure it over many episodes (headless).

    uv run play runs/a1_land_near-latest.zip                         # watch, 4x real time
    uv run play runs/a1_land_near-latest.zip --speed 16
    uv run play runs/a1_land_near-latest.zip --headless --episodes 100   # success rate
    uv run play --random configs/a1_land_near.yaml                   # untrained baseline
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
from .config import load_config
from .tasks import algo, make_env, task_of


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="model.zip (its run folder's config.yaml is used if --config is not given)")
    ap.add_argument("--config", help="task config (default: the run's config.yaml)")
    ap.add_argument("--random", metavar="CONFIG", help="play random actions on this config instead of a model")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--headless", action="store_true", help="no window, as fast as possible")
    ap.add_argument("--speed", type=float, default=4.0, help="game days per real second when watching (game: 1 at 1x warp)")
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of taking the most likely one")
    ap.add_argument("--verbose", action="store_true", help="economy: print every action")
    ap.add_argument("--url")
    ap.add_argument("--seed", type=int, default=1000)
    a = ap.parse_args(argv)

    from pathlib import Path
    if a.random:
        cfg_path = a.random
    elif a.config:
        cfg_path = a.config
    else:
        if not a.model:
            ap.error("give a model.zip, or --random CONFIG")
        found = [p for p in (Path(a.model).with_suffix(".yaml"), Path(a.model).parent / "config.yaml") if p.exists()]
        cfg_path = found[0] if found else None
        if cfg_path is None:
            ap.error(f"no config.yaml next to {a.model}: pass --config")
    cfg = load_config(cfg_path)
    model = None if a.random else algo(cfg).load(a.model, device="cpu")
    env = make_env(cfg, url=a.url, visible=not a.headless)
    economy = task_of(cfg) == "economy"
    # real seconds per step when watching: flight at `speed` game days per second, economy 2 actions a second
    step_s = 0.5 if economy else env.cfg.frame_skip * 0.05 / a.speed

    outcomes, returns, days = Counter(), [], []
    try:
        for ep in range(a.episodes):
            obs, _ = env.reset(seed=a.seed + ep)
            ret, done = 0.0, False
            while not done:
                t0 = time.perf_counter()
                mask = env.action_masks() if economy else None
                if model is None:
                    action = env.action_space.sample(mask=mask.astype(np.int8)) if economy else env.action_space.sample()
                elif economy:
                    action, _ = model.predict(obs, deterministic=not a.stochastic, action_masks=mask)
                else:
                    action, _ = model.predict(obs, deterministic=not a.stochastic)
                obs, r, term, trunc, info = env.step(action)
                ret += r
                done = term or trunc
                if economy and (a.verbose or not a.headless):
                    print(f"   day {info['days']:6.0f}  {info['action']:<22} {'' if info['ok'] else 'failed: ' + info['why']}")
                if not a.headless:
                    time.sleep(max(0.0, step_s - (time.perf_counter() - t0)))
            outcomes[info["outcome"]] += 1
            returns.append(ret)
            if info["outcome"] == "success":
                days.append(info["days"])
            extra = f"upgrades {info['upgrades']}" if economy else f"fuel {info['fuel']:5.1f}"
            if "scores" in info:      # final scenario: how the voyage home would end
                a_ = info["arrival"]
                extra += (f"\n   arrival: {'via ' + ', '.join(a_['via']) if a_['via'] else 'direct'}, {a_['eta']:.0f} days, dose {a_['doseEnd']:.0f} %, {a_['rationsEnd']:.0f} rations,"
                          f" reserve {a_['reserve']:.0%} of a landing, hull {a_['hullEnd']:.0f}/{a_['hullMax']}"
                          f"\n   scores:  " + "  ".join(f"{k} {v:.2f}" for k, v in info["scores"].items()))
            print(f"episode {ep + 1}: {info['outcome']:<14} return {ret:8.1f}  {info['days']:6.1f} days  {extra}")
            if not a.headless:
                time.sleep(1.5)
    finally:
        env.close()
    n = sum(outcomes.values())
    print(f"\n{n} episodes · success {outcomes['success'] / n:.0%} · mean return {np.mean(returns):.1f}"
          + (f" · {np.mean(days):.1f} game days to succeed" if days else ""))
    print("outcomes:", dict(outcomes))


if __name__ == "__main__":
    main()
