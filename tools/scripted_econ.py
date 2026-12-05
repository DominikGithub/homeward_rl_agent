"""A hand-written player for the economy scenario: a baseline for the RL agent, and an
end-to-end test of every macro action.

It aims for a fixed build (default: the cheapest that passes the voyage planner using only
what Mirr has) and greedily works through it: build the machines, mine what's short, craft
plates and circuits, install. It never travels.

    uv run python tools/scripted_econ.py [--watch]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from homeward_rl.econ_env import HomewardEconomyEnv  # noqa: E402

TARGET = {"tank": 3, "engine": 1, "hab": 1, "rad": 1}
MACHINES = ["hub", "smelter", "fabricator", "electrolyzer"]


def choose(env) -> str:
    s, ok = env.s, dict(zip(env.names, env.mask))
    base = (s["bases"].get(s["at"]) or {"storage": {}, "buildings": []})
    have = lambda k: s["cargo"].get(k, 0) + base["storage"].get(k, 0)
    # 1. install what's affordable
    for m, lv in TARGET.items():
        if s["modules"][m] < lv and ok[f"install_{m}"]:
            return f"install_{m}"
    # 2. keep fuel up (field kit / electrolyser)
    if s["fuel"] < 30:
        for a in ("craft_fuel2", "craft_fuel"):
            if ok[a]:
                return a
    # 3. machines, in order
    built = {t for t, _ in base["buildings"]}
    for m in MACHINES:
        if m not in built:
            if ok[f"build_{m}"]:
                return f"build_{m}"
            need = {"hub": {"iron": 8}, "smelter": {"iron": 10}, "fabricator": {"plates": 3, "silicon": 4},
                    "electrolyzer": {"iron": 6, "silicon": 2}}[m]
            return acquire(need, have, ok)
    # 4. materials for the next module
    for m, lv in TARGET.items():
        if s["modules"][m] < lv:
            return acquire(env.costs[m][s["modules"][m] + 1], have, ok)
    return "wait_10.0"


def acquire(cost: dict, have, ok) -> str:
    for k, n in cost.items():
        if have(k) >= n:
            continue
        if k == "plates":
            return "craft_plates" if ok["craft_plates"] else "mine_iron"
        if k == "circuits":
            if ok["craft_circuits"]:
                return "craft_circuits"
            return "mine_silicon" if have("silicon") < 2 else "mine_iron"
        if ok.get(f"mine_{k}"):
            return f"mine_{k}"
    return "wait_10.0"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--episodes", type=int, default=1)
    a = ap.parse_args()
    env = HomewardEconomyEnv({"max_steps": 600}, visible=a.watch)
    env.costs = env.browser.page.evaluate(
        "() => Object.fromEntries(Object.entries(HWCFG.MODULES).map(([k, m]) => [k, m.levels.map(l => l.cost || {})]))")
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=ep)
        ret, done, n = 0.0, False, 0
        while not done:
            name = choose(env)
            obs, r, term, trunc, info = env.step(env.names.index(name))
            ret += r; n += 1; done = term or trunc
            if not info["ok"] or name.startswith(("install", "build")):
                print(f"  {n:4d} day {info['days']:6.0f}  {name:<20} {'ok' if info['ok'] else 'FAILED: ' + info['why']}  r={r:+.1f}")
        v = env.s["voyage"]
        print(f"episode {ep}: {info['outcome']} after {n} actions, {info['days']:.0f} days, return {ret:.1f} · "
              f"voyage eta {v['eta']:.0f}d food {v['rationsEnd']:.0f} dose {v['doseEnd']:.0f}%")
    env.close()
