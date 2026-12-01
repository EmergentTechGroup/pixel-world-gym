# Pixel World Gym

[![License: MIT](https://img.shields.io/github/license/NullLabTests/pixel-world-gym)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](#)
[![Tests](https://img.shields.io/github/actions/workflow/status/NullLabTests/pixel-world-gym/ci.yml?label=tests)](.github/workflows/ci.yml)
[![benchmark](https://img.shields.io/badge/imagination-K8%20%3E%20K1-brightgreen)](#)

![Pixel World Gym — a K-step imagined plan picks the key, opens the door and reaches the goal](docs/demo.gif)

A tiny gridworld that is also a world-model benchmark. You can play it as a
human, or let an agent act inside it through the **same tool surface** while a
**world model** (perfect oracle or a learned table model) dreams K steps ahead
and scores plans before any real move is made.

The whole point is to *measure the value of imagination*: run the same agent
with K=1 lookahead and with K=8 rollouts, and watch the exact rule-change
('poisoned shortcut') where one-step greed walks off a cliff and K-step
imagination survives it.

```
pip install -e .          # via .venv:  .venv/bin/pip install -e .
pixel-gym status          # are the pieces of the pipeline present?
pixel-gym play            # play key_door yourself (w/s/a/d, p/o/u, q)
pixel-gym eval --quick    # baseline benchmark -> results/SUMMARY.md
```

## Scenarios

| scenario | what it is | why it's interesting |
|---|---|---|
| `goal_seek` | random 16x16 maze, walk to the `G` goal | both K=1 and K=8 solve it; it's the learned-model testbed |
| `key_door` | a `K` key sits *on* the corridor; a closed `D` door blocks the last room | 1-step greed walks onto the key, walks away, and stubs at the door forever; K=8 sees PICK -> USE -> go on inside its horizon |
| `box_push` | tiny sokoban: shove the `B` box onto the `P` pad | hard even for K=8; a genuinely adversarial test row |
| `poisoned_shortcut` | lava `!` trench between you and the goal | the naive distance map treats lava as walkable, so greedy K=1 marches in and dies; the delayed poison death only exists **inside** an 8-step dream |

Tiles: `.` floor, `#` wall, `G` goal, `D` door (closed), `k` key, `B` box,
`P` pad, `~` water, `!` lava, `@` the agent.

## Physics (short version)

One step = one `Action` among N/S/E/W/WAIT/PICK/DROP/USE. Reward is:

```
r = -0.1  +  0.5 * (dist[old] - dist[new])        (+ shaped by a naive distance map)
```

plus the event rewards: `+10` goal, `+10` box-on-pad, `+5` opening a door,
`+0.5` picking up a key, `-10` death.

**Lava poisons, it does not instantly kill.** Stepping onto lava from dry land
sets a 4-tick poison countdown; every transition afterwards ticks one; when it
reaches zero you die (even if you have walked back to dry land). Standing in the
lava does *not* refresh the timer. The naive distance map **treats lava and
closed doors as walkable**, which is exactly the trap that separates K=1 from
K=8.

## Running the benchmark / leaderboard

```
pixel-gym eval          # full table: 4 scenarios x 20 seeds x 4 baselines
pixel-gym eval --quick  # 6 seeds per scenario; must finish < 2 minutes
```

writes `results/latest.json` (all episodes) and `results/SUMMARY.md` (the
leaderboard + punchline interpretation). Baselines:

- `random` — uniform action draws.
- `greedy:perfect` — 1-step lookahead inside the PerfectModel.
- `shooting:perfect` — K=8 imagined rollouts inside the PerfectModel (the oracle upper bound).
- `shooting:learned` — K=8 rollouts inside the *learned* model.

### What the current numbers say

From the shipped quick eval:

- `key_door`: greedy K=1 solves **0%** of seeds, shooting K=8 solves **100%**.
- `poisoned_shortcut`: greedy K=1 dies **6/6** times in the lava; shooting K=8 dies **0** times.
- `goal_seek`: shooting solves 100% vs random 0%; the learned model also beats random.

## Training a learned model

The learned world model is a tabular dynamics model over (observation,
action) pairs; `TableModel` records the next window / reward / done it has seen
and answers imagined rollouts from those observations.

```
pixel-gym train --scenario goal_seek --model table --n-steps 4000 --seeds 6
```

`--seeds 6` sweeps the dataset over scenario seeds 0..5 so the table has seen
several maze layouts instead of one. `--random-fraction 0.65` biases the mix
toward cheap-but-covering random rolls at collection time. A trained
`goal_seek_table.pkl` lands in `results/checkpoints/` and `pixel-gym eval`
picks it up automatically.

A convolutional alternative (`--model conv`, torch) is implemented but is not
needed for the shipped story.

## Play and watch

```
pixel-gym play                        # control key_door yourself
pixel-gym rollout --scenario key_door --agent shooting --save clip.gif
pixel-gym rollout --scenario goal_seek --agent greedy               # ASCII stream
```

`rollout` streams one episode and can export a Pillow GIF
(`--save out.gif`) or PNG frames (`--save frames/`).

## Architecture

```
src/pixel_world_gym/
  grid.py        State, Terrain, distance_map (immutable world)
  env.py         Env + pure transition(); Obs windows; reward + poison physics
  actions.py     Action enum
  scenarios.py   the four generator layouts + solve_steps() oracle checker
  world_model/   base (Trajectory, WorldModel), perfect.py (oracle),
                 learned.py (TableModel / ConvDynamics)
  agent/         random, greedy, shooting (K-step planner), tools.py (Session)
  eval.py        EpisodeRecord, run_evaluate, summarize, SUMMARY.md writer
  cli.py         the pixel-gym entry point
```

Key design rule: **the planner only ever sees `Obs`** (11x11 windows centered
on the agent) plus the tools in `Session` (look / legal_actions / imagine /
imagine_seq / score_plan / act). Only `act` changes the real environment;
everything else is read-only or lives entirely inside a model's imagination.
Swapping "perfect simulator as model" for "learned approximation" is the
one-line change of passing a different object to the same agent.

## Tests

```
python -m pytest tests/
```

covers physics (including poison), oracle solvability of every scenario seed,
PerfectModel-vs-env exact agreement, the Session tool surface, the `pixel-gym`
CLI entry point, and an eval smoke test for the benchmark pipeline.