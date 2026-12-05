"""Gymnasium environment: fly the Homeward scout from one world to another and land.

State, action and reward are defined here, in Python. The browser only runs the game
(see js/bridge.js): it applies key presses, advances frames and reports raw numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .browser import GameBrowser


@dataclass
class FlightConfig:
    start: str = "mirr"                 # world whose parking orbit the episode starts in
    targets: list[str] = field(default_factory=lambda: ["tovan"])   # one is drawn per episode
    spawn: str = "park"                 # "park": parking orbit above `start` · "near": close to the target
    near_dist: tuple[float, float] = (120.0, 400.0)   # spawn="near": distance from the target's centre
    near_dv: float = 15.0               # spawn="near": max speed relative to the target
    t0_max: float = 1000.0              # random start day in [0, t0_max]: planets in other places
    fuel: float = 100.0                 # starting fuel (the scout's tank holds 100)
    frame_skip: int = 4                 # game frames per agent decision (1 frame = 0.05 days)
    max_steps: int = 750                # decisions per episode before truncation (750 × 0.2 = 150 days)
    max_star_dist: float = 1400.0       # leaving the star system ends the episode
    # reward weights
    r_success: float = 100.0
    r_fuel_bonus: float = 20.0          # extra × fuel fraction left when landing on the target
    r_wrong_world: float = -40.0       # landed somewhere else: giving up must not pay
    r_death: float = -50.0
    r_out_of_fuel: float = -30.0
    r_lost: float = -30.0               # drifted out of the star system
    w_dist: float = 10.0                # shaping: potential on distance to the target's ring
    w_pred: float = 10.0                # shaping: potential on the predicted closest approach
    w_fuel: float = 10.0                # cost of burning a full tank
    r_step: float = -0.01               # small cost of time
    shaping_gamma: float = 1.0          # 1: shaping sums to pure progress (see step)


OBS_DIM = 30
SCALE_D = 1000.0      # distances: a star system is ~1,400 across
SCALE_V = 50.0        # speeds: planets orbit at 25–40


def _clip(x, lo=-5.0, hi=5.0):
    return max(lo, min(hi, x))


class HomewardFlightEnv(gym.Env):
    """Discrete-time wrapper around the real game.

    Action (MultiDiscrete [3, 3, 2, 2]):
        thrust  0 none · 1 main engine (W) · 2 reverse (S)
        turn    0 none · 1 left (A)        · 2 right (D)
        borrow  0 off  · 1 hold Shift (borrow the gravity of the world whose ring you're in)
        land    0 no   · 1 press L (inside a ring: the game's autopilot brakes and lands)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: FlightConfig | dict | None = None, url: str | None = None,
                 render_mode: str | None = None, zoom: float = 600.0, visible: bool | None = None):
        """visible: show this worker's browser window (default: when render_mode == "human").
        Kept separate from render_mode, which must be the same for all parallel workers."""
        if isinstance(config, dict):   # unknown keys (e.g. from an older run's config.yaml) are ignored
            config = FlightConfig(**{k: v for k, v in config.items() if k in FlightConfig.__dataclass_fields__})
        self.cfg = config or FlightConfig()
        self.render_mode = render_mode
        if visible is None:
            visible = render_mode == "human"
        self.browser = GameBrowser(url=url, headless=not visible, zoom=zoom)
        self.action_space = spaces.MultiDiscrete([3, 3, 2, 2])
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(OBS_DIM,), dtype=np.float32)
        self.s: dict = {}
        self.target = self.cfg.targets[0]
        self.steps = 0

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c, rng = self.cfg, self.np_random
        self.target = str(rng.choice(c.targets))
        opts = dict(seed=int(rng.integers(1, 2**31)), start=c.start, target=self.target,
                    t0=float(rng.uniform(0, c.t0_max)), fuel=c.fuel)
        if c.spawn == "near":
            opts["near"] = dict(dist=float(rng.uniform(*c.near_dist)), angle=float(rng.uniform(0, 2 * math.pi)),
                                dv=float(rng.uniform(0, c.near_dv)), vAngle=float(rng.uniform(0, 2 * math.pi)),
                                heading=float(rng.uniform(-math.pi, math.pi)))
        self.s = self.browser.reset(**opts)
        self.steps = 0
        self.t_start = self.s["t"]
        self.phi = self._potential(self.s)
        return self._obs(self.s), {}

    def step(self, action):
        c = self.cfg
        thrust, turn, borrow, land = (int(a) for a in action)
        prev = self.s
        s = self.s = self.browser.step({"thrust": thrust, "turn": turn, "borrow": borrow, "land": land},
                                       c.frame_skip, self.target)
        self.steps += 1

        reward, terminated, outcome = 0.0, False, None
        # 1. terminal events
        if s["mode"] == "surface":
            terminated = True
            if s["landed"] == self.target:
                outcome = "success"
                reward += c.r_success + c.r_fuel_bonus * s["ship"]["fuel"] / s["ship"]["tankCap"]
            else:
                outcome = "wrong_world"
                reward += c.r_wrong_world
        elif s["mode"] == "dead":
            terminated, outcome = True, f"died_{s['death']}"
            reward += c.r_death
        elif s["ship"]["fuel"] < 0.5:
            terminated, outcome = True, "out_of_fuel"
            reward += c.r_out_of_fuel
        elif s["star"] is None or math.hypot(s["star"]["dx"], s["star"]["dz"]) > c.max_star_dist:
            terminated, outcome = True, "lost"
            reward += c.r_lost

        # 2. shaping: pay for progress, as a difference of potentials (Ng et al. 1999). Summed over
        #    an episode it is exactly "closeness at the end - closeness at the start", so circling
        #    can't farm it. (With gamma < 1 in gamma*phi' - phi, a negative potential would pay a
        #    small bonus on every step just for staying alive; plain phi' - phi avoids that.)
        phi = self._potential(s)
        reward += c.shaping_gamma * phi - self.phi
        self.phi = phi
        # 3. running costs
        reward -= c.w_fuel * max(0.0, prev["ship"]["fuel"] - s["ship"]["fuel"]) / s["ship"]["tankCap"]
        reward += c.r_step

        truncated = not terminated and self.steps >= c.max_steps
        if truncated:
            outcome = "timeout"
        info = {"days": s["t"] - self.t_start, "fuel": s["ship"]["fuel"]}
        if outcome:
            info.update(outcome=outcome, is_success=outcome == "success")
        return self._obs(s), float(reward), terminated, truncated, info

    def render(self):
        pass  # render_mode="human" shows the real game in a visible browser window

    def close(self):
        self.browser.close()

    # ------------------------------------------------------------------ state → numbers
    def _potential(self, s) -> float:
        """Higher is better: close to the target's ring, and on a path that passes close to it."""
        c, t = self.cfg, s["target"]
        d = max(0.0, math.hypot(t["dx"], t["dz"]) - t["ring"]) / SCALE_D
        p = max(0.0, s["pred"]["closest"] - t["ring"]) / SCALE_D
        return -c.w_dist * min(d, 2.0) - c.w_pred * min(p, 2.0)

    def _obs(self, s) -> np.ndarray:
        sh, t, star, pr = s["ship"], s["target"], s["star"], s["pred"]
        h = sh["heading"]
        ch, sn = math.cos(h), math.sin(h)

        def ego(x, z):
            """rotate a world vector into the ship's frame: (ahead, right)"""
            return x * ch + z * sn, -x * sn + z * ch

        # target: where it is and how we move relative to it
        dist = math.hypot(t["dx"], t["dz"]) or 1e-6
        ux, uz = t["dx"] / dist, t["dz"] / dist
        rvx, rvz = -t["dvx"], -t["dvz"]                       # ship velocity relative to the target
        closing = rvx * ux + rvz * uz                          # >0: getting closer
        lateral = -rvx * uz + rvz * ux
        ta, tr = ego(ux, uz)                                    # direction to target, in ship frame
        rel = math.hypot(rvx, rvz) or 1e-6
        va, vr = ego(rvx / rel, rvz / rel)                      # direction of relative velocity, ship frame
        # star: the main danger
        if star:
            sd = math.hypot(star["dx"], star["dz"]) or 1e-6
            sa, sr = ego(star["dx"] / sd, star["dz"] / sd)
            svx, svz = -star["dvx"], -star["dvz"]              # ship velocity around the star
            s_close = (svx * star["dx"] + svz * star["dz"]) / sd
            s_tan = (-svx * star["dz"] + svz * star["dx"]) / sd
        else:
            sd, sa, sr, s_close, s_tan = 1e4, 0.0, 0.0, 0.0, 0.0
        lc = s["landCand"]
        in_target_ring = lc is not None and lc["id"] == self.target
        in_other_ring = lc is not None and not in_target_ring
        end = pr["end"]
        obs = [
            ta, tr,                                             # 0-1   target direction (ahead, right)
            _clip(math.log1p(dist / t["ring"]) / 3),            # 2     log distance in rings
            _clip((dist - t["ring"]) / SCALE_D),                # 3     distance to the ring
            _clip(closing / SCALE_V), _clip(lateral / SCALE_V),  # 4-5   relative velocity: closing, sideways
            _clip(rel / SCALE_V),                               # 6     relative speed
            va, vr,                                             # 7-8   relative velocity direction, ship frame
            ch, sn,                                             # 9-10  heading (world frame)
            ux, uz,                                             # 11-12 target direction (world frame)
            sa, sr,                                             # 13-14 star direction, ship frame
            _clip(math.log1p(sd / 30) / 4),                     # 15    log distance to the star
            _clip(s_close / SCALE_V), _clip(s_tan / SCALE_V),   # 16-17 velocity around the star
            _clip(math.log1p(max(0.0, pr["closest"] - t["ring"]) / t["ring"]) / 3),  # 18 predicted miss
            _clip(pr["closestIn"] / 50),                        # 19    days until the closest pass
            float(end == self.target),                          # 20    drifting into the target
            float(pr["endKind"] in ("star", "giant")),          # 21    drifting into a star / gas giant
            float(end is not None and end != self.target and pr["endKind"] not in ("star", "giant")),  # 22
            _clip(pr["endIn"] / 20) if end else 0.0,            # 23    days until that impact
            float(in_target_ring),                              # 24    inside the target's dashed ring
            _clip(lc["rel"] / 45) if in_target_ring else 0.0,   # 25    speed vs landing limit (45)
            float(in_other_ring),                               # 26    inside another world's ring
            sh["fuel"] / sh["tankCap"],                         # 27    fuel
            sh["hull"] / sh["hullMax"],                         # 28    hull
            1.0 - self.steps / self.cfg.max_steps,              # 29    time left (makes the time limit observable)
        ]
        return np.asarray(obs, dtype=np.float32)
