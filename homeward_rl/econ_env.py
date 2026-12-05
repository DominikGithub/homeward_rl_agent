"""Gymnasium environment: mine, craft, build and upgrade the ship until it can reach Earth.

Goals (config `goal`): "upgrades" (B1), "voyage" (B2: the planner says yes), "arrival" (C, the final
scenario: decide when to launch for Earth, scored on how well the ship would arrive).

One step is one *macro action* ("mine iron", "build a smelter", "fly to Kesh"). The browser runs
each one with the game's own functions (see js/economy.js). Actions that are impossible right
now are masked out, so the agent only chooses between things it can actually do.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .browser import GameBrowser

RAW = ["ice", "iron", "silicon", "carbon", "uranium", "crystal"]          # minable on the surface
MACHINES = ["electrolyzer", "smelter", "fabricator", "greenhouse", "enricher", "forge", "workshop"]


@dataclass
class EconConfig:
    worlds: list[str] = field(default_factory=lambda: ["mirr", "tovan", "ossa", "kesh", "brann"])
    start: str = "mirr"
    t0_max: float = 1000.0
    extra: dict = field(default_factory=dict)       # head start: {"cargo": {...}, "modules": {...}, "fuel": n}
    # goal: "voyage" = the voyage planner says this ship survives Harbor → Earth
    #       "upgrades" = install `goal_count` module levels (an easier first stage)
    #       "arrival" = the final scenario: launch for Earth when ready, scored on the arrival
    goal: str = "voyage"
    goal_count: int = 1
    wait_days: float = 10.0
    max_steps: int = 2000
    max_days: float = 2000.0        # game-time limit: the crew can't wait forever
    # rewards
    r_success: float = 100.0
    r_death: float = -50.0
    w_goal: float = 10.0            # shaping: potential on how far the ship is from surviving the voyage
    r_new_recipe: float = 1.0       # first time each recipe is crafted
    r_new_building: float = 2.0     # first time each building type is built
    r_upgrade: float = 3.0          # every module level installed
    r_step: float = -0.02           # every action costs a little
    r_day: float = -0.01            # every game day costs (so waiting and wandering aren't free)
    r_failed: float = -0.5          # an allowed action that still did nothing
    shaping_gamma: float = 1.0      # 1: shaping sums to pure progress, no per-step bonus
    # final scenario ("arrival"): landing on Earth matters most, then five quality scores (0…1 each)
    r_lost: float = -50.0           # launched, but the ship would not make it
    r_timeout: float = -50.0        # never launched: stranded
    w_time: float = 10.0            # short trip: 1 - days / eta_ref
    w_health: float = 10.0          # low radiation dose on arrival: 1 - dose / 100
    w_food: float = 10.0            # rations left on arrival: rations / food_ref
    w_reserve: float = 10.0         # fuel kept for a second landing approach (share of one landing)
    w_hull: float = 10.0            # hull left after the Long Dark's rocks
    eta_ref: float = 1000.0
    food_ref: float = 30.0
    probe_targets: list[str] = field(default_factory=lambda: ["wanderer", "hollow", "ember"])   # rogue worlds


def action_list(cfg: EconConfig, hw: dict) -> list[tuple]:
    acts: list[tuple] = []
    acts += [("mine", r) for r in RAW]
    acts += [("craft", r["id"]) for r in hw["RECIPES"]]
    acts += [("build", "hub")] + [("build", m) for m in MACHINES]
    acts += [("build", "extractor", r) for r in RAW]
    acts += [("install", m) for m in hw["MODULE_ORDER"]]
    acts += [("load", None), ("store", None), ("wait", cfg.wait_days)]
    acts += [("travel", w) for w in cfg.worlds]
    if cfg.goal == "arrival":
        acts += [("probe", w) for w in cfg.probe_targets]      # send a robot probe ahead: it builds a depot
        acts += [("launch", None)]                              # set off for Earth (from Harbor)
    return acts


def _log(x, scale=100.0):
    return math.log1p(max(0.0, x)) / math.log1p(scale)


class HomewardEconomyEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, config: EconConfig | dict | None = None, url: str | None = None,
                 render_mode: str | None = None, visible: bool | None = None):
        if isinstance(config, dict):
            config = EconConfig(**{k: v for k, v in config.items() if k in EconConfig.__dataclass_fields__})
        self.cfg = config or EconConfig()
        self.render_mode = render_mode
        visible = (render_mode == "human") if visible is None else visible
        self.browser = GameBrowser(url=url, headless=not visible)
        self.hw = self.browser.page.evaluate(
            "() => ({ RECIPES: HWCFG.RECIPES.map(r => ({id: r.id})), MODULE_ORDER: HWCFG.MODULE_ORDER, ITEMS: HWCFG.ITEMS,"
            " MAXLV: Object.fromEntries(Object.entries(HWCFG.MODULES).map(([k, m]) => [k, m.levels.length - 1])) })")
        self.browser.call("econSetup", {"worlds": self.cfg.worlds, "arrival": self.cfg.goal == "arrival"})
        self.actions = action_list(self.cfg, self.hw)
        self.names = ["_".join(str(x) for x in a if x is not None) for a in self.actions]
        self.items = self.hw["ITEMS"]
        self.action_space = spaces.Discrete(len(self.actions))
        n_obs = len(self._obs(self._dummy_state()))
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(n_obs,), dtype=np.float32)
        self.mask = np.ones(len(self.actions), dtype=bool)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c, rng = self.cfg, self.np_random
        self.s = self.browser.call("econReset", {"seed": int(rng.integers(1, 2**31)), "start": c.start,
                                                 "t0": float(rng.uniform(0, c.t0_max)), "extra": c.extra})
        self.mask = np.asarray(self.browser.call("econMask", self.actions), dtype=bool)
        self.steps, self.t_start = 0, self.s["t"]
        self.crafted, self.built = set(self.s["stats"]["crafted"]), set(self.s["stats"]["built"])
        self.upgrades = self.s["stats"]["upgrades"]
        self.phi = self._potential(self.s)
        return self._obs(self.s), {"action_mask": self.mask}

    def step(self, action):
        c = self.cfg
        res = self.browser.call("econAct", list(self.actions[int(action)]), self.actions)
        s = self.s = res["state"]
        self.mask = np.asarray(res["mask"], dtype=bool)
        self.steps += 1

        reward = c.r_step + c.r_day * res["days"]
        if not res["ok"]:
            reward += c.r_failed
        # milestones: new things learned, upgrades installed (one-off, can't be farmed)
        for k in set(s["stats"]["crafted"]) - self.crafted:
            reward += c.r_new_recipe
            self.crafted.add(k)
        for k in set(s["stats"]["built"]) - self.built:
            reward += c.r_new_building
            self.built.add(k)
        reward += c.r_upgrade * (s["stats"]["upgrades"] - self.upgrades)
        self.upgrades = s["stats"]["upgrades"]

        terminated, outcome, final = False, None, c.goal == "arrival"
        out_of_time = self.steps >= c.max_steps or s["t"] - self.t_start >= c.max_days
        scores = None
        if s["mode"] == "dead":
            terminated, outcome = True, "died"
            reward += c.r_death
        elif final and self.actions[int(action)][0] == "launch" and res["ok"]:
            a = self.best_arrival(s)
            scores = self.scores(a)
            terminated, outcome = True, "success" if a["arrives"] else "lost"
            reward += (c.r_success + self.quality(scores)) if a["arrives"] else c.r_lost
        elif final and out_of_time:
            terminated, outcome = True, "timeout"
            reward += c.r_timeout
        elif not final and self._goal_reached(s):
            terminated, outcome = True, "success"
            reward += c.r_success
        # shaping: progress toward a ship that survives the voyage (and, in the final scenario,
        # toward a better arrival). In the final scenario every end has potential 0, so the
        # shaping can't pay for a good ship that never launched.
        phi = 0.0 if (final and terminated) else self._potential(s)
        reward += c.shaping_gamma * phi - self.phi
        self.phi = phi

        truncated = not terminated and out_of_time
        if truncated:
            outcome = "timeout"
        if not self.mask.any():           # nothing left to do (should not happen: "wait" is always allowed)
            truncated, outcome = True, "stuck"
        info = {"action_mask": self.mask, "days": s["t"] - self.t_start, "upgrades": s["stats"]["upgrades"],
                "action": self.names[int(action)], "ok": res["ok"], "why": res["why"]}
        if outcome:
            info.update(outcome=outcome, is_success=outcome == "success")
        if scores is not None:
            info.update(scores=scores, arrival=a)
        return self._obs(s), float(reward), terminated, truncated, info

    def action_masks(self) -> np.ndarray:          # used by MaskablePPO
        return self.mask

    def close(self):
        self.browser.close()

    # ------------------------------------------------------------------ goal + shaping
    def _goal_reached(self, s) -> bool:
        if self.cfg.goal == "upgrades":
            return s["stats"]["upgrades"] >= self.cfg.goal_count
        return s["voyage"]["ok"]

    def _potential(self, s) -> float:
        """How far the ship is from surviving the voyage home (0 = it would make it).
        Final scenario: plus how good the arrival would be if it launched now."""
        if self.cfg.goal not in ("voyage", "arrival"):
            return 0.0
        v = self.best_arrival(s) if self.cfg.goal == "arrival" else s["voyage"]
        deficit = (min(3.0, max(0.0, v["doseEnd"] - 100) / 100)          # radiation over the lethal dose
                   + min(3.0, max(0.0, -v["rationsEnd"]) / 50)            # rations short at the end
                   + (0.0 if v.get("okRocks", True) else 1.0))           # too fast to dodge rocks
        phi = -self.cfg.w_goal * deficit
        if self.cfg.goal == "arrival":
            phi += self.quality(self.scores(v))
        return phi

    def best_arrival(self, s) -> dict:
        """The final scenario: of the routes home (direct, via the depots), the one the pilot would
        take: one that arrives, then the better score."""
        return max(s["arrival"], key=lambda a: (a["arrives"], self.quality(self.scores(a))))

    def scores(self, a) -> dict:
        """The final scenario's five arrival criteria, each 0 (bad) … 1 (good)."""
        c, clip = self.cfg, lambda x: float(min(1.0, max(0.0, x)))
        return {"time": clip(1 - a["eta"] / c.eta_ref), "health": clip(1 - a["doseEnd"] / 100),
                "food": clip(a["rationsEnd"] / c.food_ref), "reserve": clip(a["reserve"]),
                "hull": clip(a["hullEnd"] / max(1, a["hullMax"]))}

    def quality(self, sc: dict) -> float:
        c = self.cfg
        return (c.w_time * sc["time"] + c.w_health * sc["health"] + c.w_food * sc["food"]
                + c.w_reserve * sc["reserve"] + c.w_hull * sc["hull"])

    # ------------------------------------------------------------------ state → numbers
    def _obs(self, s) -> np.ndarray:
        W = self.cfg.worlds
        o = [float(s["at"] == w) for w in W]                                # where am I
        o += [s["fuel"] / s["tankCap"], s["fuel"] / 550, s["hull"] / s["hullMax"],
              s["rations"] / max(1, s["habCap"]), s["dose"] / 100,
              sum(s["cargo"].values()) / s["cargoCap"], s["cargoCap"] / 220]
        o += [s["modules"][m] / max(1, self.hw["MAXLV"][m]) for m in self.hw["MODULE_ORDER"]]   # ship upgrades
        o += [_log(s["cargo"].get(k, 0)) for k in self.items]              # hold
        for w in W:                                                          # every world
            b = s["bases"].get(w)
            types = [t for t, _ in b["buildings"]] if b else []
            o.append(float(b is not None))
            o += [float(m in types) for m in MACHINES]
            o += [sum(1 for t, r in (b["buildings"] if b else []) if t == "extractor" and r == res) / 3 for res in RAW]
            o += [_log((b["storage"] if b else {}).get(k, 0), 300) for k in self.items]
            o += [_log(s["left"].get(w, {}).get(r, 0), 500) for r in RAW]
            tr = s["travel"].get(w)
            o += [min(2.0, tr["fuel"] / 100) if tr else 0.0, min(2.0, tr["days"] / 100) if tr else 0.0,
                  float(tr is not None and tr["fuel"] <= s["fuel"])]
        v = s["voyage"]                                                      # the voyage home, as the planner sees it
        o += [min(5.0, v["doseEnd"] / 100), max(-5.0, min(5.0, v["rationsEnd"] / 100)), float(v["okRocks"]),
              min(5.0, v["cruise"] / 500), min(5.0, v["eta"] / 1000), float(v["ok"])]
        if self.cfg.goal == "arrival":                                       # what launching now would give
            a = self.best_arrival(s)
            o += [float(a["arrives"]), float(bool(a.get("via")))] + list(self.scores(a).values())
            for w in self.cfg.probe_targets:                                  # robot probes and depots
                d = s["depots"].get(w, {"state": 0, "fuel": 0, "rations": 0})
                o += [d["state"] / 3, d["fuel"] / 500, d["rations"] / 120]
        days = s.get("t", 0) - getattr(self, "t_start", s.get("t", 0))
        o += [1.0 - getattr(self, "steps", 0) / self.cfg.max_steps, 1.0 - days / self.cfg.max_days]   # time left
        return np.clip(np.asarray(o, dtype=np.float32), -5, 5)

    def _dummy_state(self) -> dict:
        return {"at": None, "fuel": 0, "tankCap": 1, "hull": 0, "hullMax": 1, "rations": 0, "habCap": 1, "dose": 0,
                "cargo": {}, "cargoCap": 1, "modules": {m: 0 for m in self.hw["MODULE_ORDER"]}, "bases": {},
                "left": {}, "travel": {}, "voyage": {"doseEnd": 0, "rationsEnd": 0, "okRocks": True, "cruise": 0,
                                                     "eta": 0, "ok": False},
                "arrival": [{"arrives": False, "via": [], "eta": 1e9, "doseEnd": 0, "rationsEnd": 0, "reserve": 0,
                             "hullEnd": 0, "hullMax": 1}], "depots": {}}
