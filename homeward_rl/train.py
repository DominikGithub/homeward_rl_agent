"""Train a PPO agent on Homeward.

    uv run train configs/a1_land_near.yaml                  # 8 headless browsers
    uv run train configs/a1_land_near.yaml --watch          # + worker 0 in a visible browser
    uv run train configs/a2_mirr_to_tovan.yaml --init-from runs/a1_land_near-latest.zip
    uv run train configs/b2_reach_earth.yaml
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import yaml
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .callbacks import OutcomeCallback
from .config import load_config
from .tasks import algo, make_env as make_task_env, task_of

RUNS = Path(__file__).resolve().parent.parent / "runs"


def make_env(cfg: dict, rank: int, seed: int, url: str | None, watch: bool, log_dir: Path):
    def thunk():
        env = make_task_env(cfg, url=url, visible=watch)
        env = Monitor(env, str(log_dir / f"worker{rank}"), info_keywords=("outcome",))
        env.reset(seed=seed + rank)
        return env
    return thunk


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="task config, e.g. configs/a1_land_near.yaml")
    ap.add_argument("--n-envs", type=int, help="parallel browsers (default: from config)")
    ap.add_argument("--timesteps", type=int, help="total agent steps (default: from config)")
    ap.add_argument("--watch", action="store_true", help="show worker 0 in a visible browser window")
    ap.add_argument("--url", help="game URL or path (default: ../homeward/dist/homeward.html)")
    ap.add_argument("--device", default="cpu", help="cpu | cuda | auto (an MLP policy is fastest on cpu)")
    ap.add_argument("--init-from", help="continue from a saved model.zip (e.g. the previous curriculum stage)")
    ap.add_argument("--name", help="run name (default: <config>-<time>)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    tr = cfg.get("train", {})
    n_envs = a.n_envs or tr.get("n_envs", 8)
    total = a.timesteps or tr.get("total_timesteps", 1_000_000)
    name = a.name or f"{cfg['name']}-{time.strftime('%Y%m%d-%H%M%S')}"
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    fns = [make_env(cfg, i, a.seed, a.url, a.watch and i == 0, run / "monitor") for i in range(n_envs)]
    (run / "monitor").mkdir(exist_ok=True)
    venv = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)

    ppo_kw = dict(cfg["ppo"])
    Algo = algo(cfg)
    if a.init_from:
        model = Algo.load(a.init_from, env=venv, device=a.device, tensorboard_log=str(RUNS / "tb"),
                         custom_objects={k: v for k, v in ppo_kw.items() if k != "policy_kwargs"})
        print(f"continuing from {a.init_from}")
    else:
        model = Algo("MlpPolicy", venv, device=a.device, verbose=1, seed=a.seed,
                    tensorboard_log=str(RUNS / "tb"), **ppo_kw)

    callbacks = CallbackList([
        OutcomeCallback(known=OutcomeCallback.logged_outcomes((RUNS / "tb").glob(f"{name}_*"))
                        if a.init_from else None),
        CheckpointCallback(save_freq=max(1, tr.get("checkpoint_every", 100_000) // n_envs),
                           save_path=str(run / "checkpoints"), name_prefix="model"),
    ])
    print(f"run {name}: task {task_of(cfg)} ({Algo.__name__}), {n_envs} browsers, {total:,} steps, device {model.device}. TensorBoard: uv run tensorboard --logdir runs/tb")
    try:
        model.learn(total_timesteps=total, callback=callbacks, tb_log_name=name,
                    reset_num_timesteps=not a.init_from, progress_bar=True)
    except KeyboardInterrupt:
        print("interrupted: saving what was learned so far")
    finally:
        model.save(run / "model.zip")
        venv.close()
    latest = RUNS / f"{cfg['name']}-latest.zip"
    shutil.copy(run / "model.zip", latest)
    shutil.copy(run / "config.yaml", latest.with_suffix(".yaml"))   # play reads it
    print(f"saved {run / 'model.zip'} (and {latest})")


if __name__ == "__main__":
    main()
