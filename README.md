# Homeward RL

Reinforcement-learning agents (PPO) that learn to play [Homeward](https://github.com/DominikGithub/homeward)
inside the real game, running in a browser.

## How the training works

- **The real game, not a copy.** Each worker is a browser running Homeward. The game's own clock is
  frozen: the trainer advances it step by step. A decision always covers the same game time,
  however fast or slow the machine is.
- **No screenshots.** The agent reads the game's own numbers (positions, fuel, cargo, bases, the
  predicted flight path) through a small JavaScript bridge. It acts by pressing the game's keys, or by
  calling what the game's buttons call. Headless workers skip drawing entirely.
- **Parallel.** 8 headless browsers collect experience at once. One can be visible (`--watch`).
- **Trial and error.** The agent starts out acting at random. After every 16k decisions it updates its
  policy: actions that led to more reward than expected become more likely.

### Why not "win the game" in one go?

Winning takes hours of play: mining, crafting, building and upgrading, then a voyage of hundreds of
days. That is far too long a chain for an agent that starts out random. So the game is split into
scenarios with their own agents, trained easiest first (a curriculum). Each has a config file in
`configs/` named after it:

| Skill | Scenario | Config | Goal |
|---|---|---|---|
| **A. Flying** | A1 | `a1_land_near.yaml` | start near Tovan: get into its ring and land |
| | A2 | `a2_mirr_to_tovan.yaml` | from orbit above Mirr: transfer to Tovan and land |
| **B. Building the ship** | B1 | `b1_first_upgrades.yaml` | on Mirr: found a base, build machines, install 8 upgrades |
| | B2 | `b2_reach_earth.yaml` | from the crash on Mirr, in the Kael system: upgrade the ship until the planner says it can reach Earth |
| **C. Going home** (final) | C | `c_go_home.yaml` | from the crash on Mirr, all of the Andara galaxy: build the best ship, send probes ahead, launch from Harbor; scored on the arrival |
| next | | | fly the voyage for real · B's and C's travel flown by A's pilot instead of the stand-in |

Splitting a long task into a skill that *decides what to do* (B, C) and one that *does it* (A) is
called hierarchical RL. B and C treat "fly to Kesh" as one action and use a stand-in for A (below).

## A. Flying

Scenarios A1 (`a1_land_near.yaml`) and A2 (`a2_mirr_to_tovan.yaml`). Each episode starts on a
random day between 0 and 1000, so the planets are somewhere else every time.

### State (30 numbers)

All scaled to roughly −1…1. Directions are given **relative to the ship's nose** ("ahead / to the
right"), which is easier to learn than map coordinates.

| Group | Numbers |
|---|---|
| Target world | direction, distance, distance to its dashed ring |
| Motion vs target | closing speed, sideways speed, total speed, direction of motion |
| Ship | heading, fuel, hull |
| Star | direction, distance, speed toward it and around it |
| Predicted path (the dashed line the player sees) | closest pass to the target and when; whether it ends on the target, in a star or gas giant, or on another world |
| Landing | inside the target's ring? speed vs the landing limit (45) · inside another world's ring? |
| Time | fraction of the episode left |

### Action (every 0.2 game days)

Four choices at once (3 × 3 × 2 × 2 = 36 combinations):

| Choice | Options | Game key |
|---|---|---|
| Thrust | none · main engine · reverse | W / S |
| Turn | none · left · right | A / D |
| Borrow gravity | off · on | Shift |
| Land | no · yes | L |

**Land** is a *macro action*: inside a ring, the game's autopilot turns, brakes and lands while the
agent waits. The **Ship OS** course plotter (F, N) is switched off: the agent has to learn to navigate.

### Reward

| Event | Reward |
|---|---|
| Land on the target | **+100**, plus up to +20 for fuel left |
| Land on another world (giving up) | −40 |
| Run out of fuel / drift out of the system | −30 |
| Die (star, crash) | −50 |
| Every step · fuel burned | −0.01 · −10 per full tank |
| Getting closer (shaping) | change in "closeness" to the target's ring and of the predicted path's closest pass |

**Shaping.** The +100 is too rare to learn from at first, so every step also pays for *progress*:
closeness after the step minus closeness before. Summed over an episode this is just "closeness at
the end minus at the start". Flying away pays it back, so circling can't farm points (potential-based
shaping, Ng et al. 1999).

**An episode ends** on landing, death, an empty tank, leaving the star system, or after 60 (A1) /
150 (A2) game days.

## B. Building the ship for the trip home

Scenarios B1 (`b1_first_upgrades.yaml`) and B2 (`b2_reach_earth.yaml`), in the Kael system. The
agent starts as a new game does: crashed on Mirr with 12 fuel and 4 iron. In B2 it succeeds when the
game's **voyage planner** (the star map's "would this ship survive Harbor → Earth?") says yes.
The planner checks rations, radiation dose and rock warning time for the current modules, the same
test the game's `npm run check` uses. B1 is the warm-up: succeed after installing 8 module levels.

### Action (one macro action per step, 49 in total)

| Action | What the game does |
|---|---|
| mine *resource* (6) | walk to the nearest deposit of it, hold E for up to 10 units (walking and mining take game time) |
| craft *recipe* (10) | the craft panel's ×5 button: fuel, plates, circuits, rods, rations, … |
| build *machine* (8) · extractor on *resource* (6) | place a building next to the pad, or an extractor on a deposit |
| install *module* (11) | the next level of engine, tank, hull, pantry, shield, scoop, … |
| load all · store all | move cargo between the ship's hold and this world's base |
| wait | let 10 days pass (extractors keep digging) |
| travel to *world* (5) | Mirr, Tovan, Ossa, Kesh (uranium) · Brann: skim helium-3 (needs a gas scoop) |

**Action masking.** At most moments most actions are impossible (no materials, not landed, tank
full). The game is asked which ones would work, and the agent only chooses among those. That's
MaskablePPO: PPO plus a mask.

**Travel is a stand-in for skill A.** It costs what the flight would: fuel from the rocket equation
(launch, transfer orbit, landing, +15 % for imperfect piloting, heavier ships pay more) and the transfer
time. The ship then lands at the target. Skimming Brann is flown for real by the game's physics.

### State (~200 numbers)

| Group | Numbers |
|---|---|
| Where | which world, or orbiting Brann |
| Ship | fuel, hull, rations, radiation dose, hold use, every module's level, every item in the hold |
| Every world | base yes/no, which machines, extractors per resource, base storage per item, deposits left per resource, fuel and days to fly there (and whether the tank allows it) |
| The voyage home | what the planner predicts: dose, rations at the end, rock warning, cruise speed, trip length |
| Time | actions and game days left |

### Reward

| Event | Reward |
|---|---|
| The planner says the ship would make it | **+100** (episode ends) |
| Each module level installed | +3 |
| First time each recipe is crafted · each building type is built | +1 · +2 (once each) |
| Getting closer to a ship that survives (shaping) | change in "deficit": dose over 100 %, rations short, too fast for rocks |
| Every action · every game day | −0.02 · −0.01 |
| An allowed action that still failed (e.g. no room to build) | −0.5 |

**An episode ends** on success, or after 1,500 actions or 2,000 game days.

## C. Going home (the final scenario)

Scenario C (`c_go_home.yaml`). Passing the planner is only the minimum bar; C grades how the trip
home would end, and opens up everything the game offers on the way:
- **All of the Andara galaxy:** the 13 worlds of the Kael, Serrat, Ilun and Lastlight systems, so
  every material can be had (crystal only grows on Vitra and Nim in Ilun) and every ship module
  can be built. Travel between star systems is a stand-in too: escape the star, coast at 50 units a
  day (months, with the deep-space rules for food and radiation), fall into the next star's well.
- **Robot probes:** *send probe to* Wanderer, Hollow or Ember, the rogue worlds of the Long Dark.
  The game's probe flies there and builds a depot that slowly fills with fuel and rations.
- **Launch for Earth:** only from Harbor; it ends the episode. Building longer costs game days, so
  the agent has to decide when the ship (and the depots) are good enough.

Actions and state are B's, plus these (61 actions, ~520 numbers: the depots' state, and what
launching now would give).

| On launch | Reward |
|---|---|
| The ship arrives and lands on Earth | **+100** |
| … plus each criterion, 0 to 1, × 10 | **time**: 1 − trip days / 1000 · **health**: 1 − dose / 100 % · **food**: rations left / 30 · **reserve**: fuel for a second landing approach · **hull**: hull left |
| The ship would not make it | −50 |
| Never launched within 4,000 actions or 5,000 game days | −50 |

Landing counts most: the five criteria together are worth at most 50, so no ship that fails can
outscore one that lands. Weights and thresholds are in the config. The shaping also pays for
improving the predicted arrival while building, and pays it all back if the ship never launches.

The arrival is an **estimate**: the voyage is not flown. From Harbor with a full tank and pantry,
the pilot takes the better of two routes:
- **Direct** to Earth, or **via the depots** (each rogue world with a depot online by the time the
  ship gets there): refuel and restock from what it holds, rest until the dose has healed.
- The pilot keeps fuel to land at the end of each leg plus the largest reserve (one landing, ¾, ½,
  ¼, none) for which the trip still survives. Less fuel to burn means a slower cruise: a longer
  trip, more radiation, more food eaten.
- Rocks in the Long Dark come in clusters; one is dodged unless the warning time (sensor range ÷
  speed) is short. A deflector vaporises rocks while charged; armour softens hits. This gives the
  expected hull left.

| Build | Route | Arrives? | Trip | Dose | Rations | Reserve | Hull | Reward |
|---|---|---|---|---|---|---|---|---|
| Chem II, Tank IV, Pantry, Water jacket (the planner loophole) | direct | no: no fuel left to land and still eat | 624 d | 93 % | runs out | 0 | 87 % | −50 |
| Chem II, Tank III, Cold store, Laminate | direct | yes | 1,032 d | 99 % | 9 | ½ | 99 % | 118 |
| Slow ark (Chem II, Tank IV, Ark hold, closed loop, orchard, laminate, armoured hull) | direct | no: 109 % dose | | | | | | −50 |
| Slow ark, probes sent 600 days before | via 3 depots | yes | 1,486 d | 39 % | 180 | full | 100 % | 136 |
| Fusion runner (fusion, Tank IV, radar, Cold store, recycler, laminate, armoured hull) | direct | yes | 260 d | 25 % | 92 | full | 94 % | 144 |
| Lattice, Tank IV, deep radar, Deflector II, magnetic shield, Bastion hull, Cold store, recycler | direct | yes | 85 d | 4 % | 104 | full | 100 % | 149 |

## Quickstart - Train RL Model

```bash
# once: build the game (sibling repo) and install
(cd ../homeward && npm install && npm run build)
uv sync
uv run playwright install chromium

# dashboard → http://localhost:6006
uv run tensorboard --logdir runs/tb

# A. flying (A1: 1M steps, under an hour with 8 workers on a desktop CPU)
uv run train configs/a1_land_near.yaml --watch       # --watch: worker 0 in a visible window
uv run play runs/a1_land_near-latest.zip             # watch the trained agent
uv run play runs/a1_land_near-latest.zip --headless --episodes 100   # success rate
uv run train configs/a2_mirr_to_tovan.yaml --init-from runs/a1_land_near-latest.zip

# B. building the ship
uv run train configs/b1_first_upgrades.yaml
uv run train configs/b2_reach_earth.yaml --init-from runs/b1_first_upgrades-latest.zip
uv run play runs/b2_reach_earth-latest.zip           # prints every action while you watch

# C. going home (starts from scratch: more actions and inputs than B, so B's model doesn't fit)
uv run train configs/c_go_home.yaml --watch
uv run play runs/c_go_home-latest.zip                # also prints the arrival and its scores

# baselines
uv run play --random configs/a1_land_near.yaml --headless --episodes 100
uv run python tools/scripted_econ.py                 # a hand-written player for B2
```

`--url http://grid.resolve.bar:8084` trains against the deployed game instead of the local build.
B and C also read the game's `src/config.js` from the sibling repo, so the two must be the same version.
Each run goes to `runs/<name>/` (model, checkpoints, the exact config used).

### Stop and resume training

```bash
# stop: Ctrl-C in its terminal, or for a run in the background:
pkill -INT -f "train configs/b2_reach_earth"       # saves runs/<name>/model.zip

# resume under the same name: the dashboard curve and step count continue
uv run train configs/b2_reach_earth.yaml --name <name> --init-from runs/<name>/model.zip --timesteps 500000
```

- `--timesteps` is how many steps to add, not the total: give what is still missing.
- If the process died without saving (crash, reboot), resume from the newest checkpoint instead:
  `--init-from runs/<name>/checkpoints/model_<steps>_steps.zip`. They are written every
  `checkpoint_every` steps (set in the config, 100k to 500k).
- To watch a checkpoint, pass its config: `uv run play runs/<name>/checkpoints/model_250000_steps.zip --config runs/<name>/config.yaml`
- Resuming under the same name overwrites that run's `monitor/` episode logs.
- Every run that ends, even a short test, replaces `runs/<config>-latest.zip`.

### In the dashboard

| Curve | Meaning |
|---|---|
| `rollout/success_rate` | share of recent episodes that reached the goal (the one to watch) |
| `rollout/ep_rew_mean`, `ep_len_mean` | average reward and length of an episode |
| `outcome/*` | how episodes end: `success`, `timeout`, `died_star`, `out_of_fuel`, … · `success_days`: game days a success took |
| `arrival/*` | C: the five scores (0…1) of recent launches: `time`, `health`, `food`, `reserve`, `hull` |
| `train/entropy_loss` | how random the policy still is (closer to 0 = more decided) |
| `train/approx_kl`, `clip_fraction` | how much each update changes the policy (spikes = unstable) |
| `train/explained_variance` | how well the agent predicts its own future reward (→ 1 is good) |

### What to expect

| | Random | Hand-written | Trained |
|---|---|---|---|
| A1 `a1_land_near.yaml` | 3 % | – | 69 % after 314k steps, **97 %** after 1M |
| B2 `b2_reach_earth.yaml` | 0 % (25 % with no time limit, after 6,600+ days) | 100 %, **91 days**, 49 actions | 100 % after 160k steps; **85 days** after 1M |

![A1 training curves](docs/a1_land_near-1.svg)
![B2 training curves](docs/b2_reach_earth-1.svg)

Success rate is measured while training, with sampled actions (hence 91 % vs 97 % above). Once the
agent succeeds, it gets faster: fewer game days per success. After 1M steps the B2 agent needs 85
game days, faster than the hand-written player's 91.
Redraw from your own runs: `uv run python tools/plot_metrics.py a1_land_near-1 b2_reach_earth-1`

`play` takes the most likely action by default. Early in training that can be worse than sampling:
if "press L" is never the single most likely choice, it is never pressed. Compare with `--stochastic`.

**The planner can be gamed.** Chem II + Tank IV + Pantry + Water jacket passes it, built from Mirr's
ice, iron and silicon alone: no uranium, helium-3 or crystal. It arrives with 2 rations and an 89 %
dose. The hand-written player aims for exactly this build, and the B2 agent found it too: it builds it in
every episode, on Mirr alone. A reward measures what it measures, not what the designer meant
(*specification gaming*). C's arrival score closes this gap: the loophole ship can't land.

### GPU

Training runs on the CPU (`--device cpu`, the default). The policies are small networks (2 × 64) trained
in minibatches of 64. Moving them to the GPU costs more than it saves: in one measurement an update took 8.7 s on the CPU
and 13.9 s on the GPU (check yours with `uv run python tools/bench.py`). The time goes into the browsers running the
game. The GPU pays off with large networks or batches, or when learning from pixels. The `--watch` window
does draw with the GPU.

## Tuning

Everything is in `configs/`. `_ppo_defaults.yaml` lists the PPO settings (the library defaults,
unchanged); a task file can override any of them. The task files set the environment: start, goal,
episode length and reward weights.
