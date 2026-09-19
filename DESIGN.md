# Pixel World Gym — Design

A small research gym for measuring **imagination in a tool-using agent**.
The agent does not act from a giant policy net; it *plans*: `observe ->
imagine K steps in a world model -> choose action -> act in the real sim ->
score`.

Everything lives in `src/pixel_world_gym`. The single measurable claim this
project is built to test:

> A planner that rolls out K steps in a world model beats a greedy 1-step
> policy wherever the best action is not the immediate one — doors that need a
> key, pods that need a box pushed, and shortcuts that end in lava.

## Architecture

```
observe (Obs) -> world model (imagine) -> planner (shoot) -> act (Env)
```

* **Env** — NumPy grid state + a *pure* transition function `transition(state, action) -> next_state, reward, done`.
* **Obs** — egocentric window (default 11x11 window, 7x7 crop) + inventory +
  step + last reward + a local `dist` channel (see shaping below).
* **WorldModel (Protocol)** — `reset_from_obs`, `imagine`, `imagine_rollout`.
  Two implementations: `PerfectModel` (wraps the real pure transition; the
  oracle upper bound) and a learned `TableModel` / tiny `ConvDynamics`.
* **Agent tools** (`agent/tools.py`) — `look`, `legal_actions`, `imagine`,
  `imagine_seq`, `score_plan`, `act`, `reset`, closed over a `Session`.
* **Planner** — depth-limited random shooting: sample N action sequences of
  length K, score each with an imagination rollout (discounted return +
  death/goal flags), execute the first action of the best one (receding
  horizon).

## Grid rules (deterministic unless slips are enabled)

Terrain: `EMPTY WALL WATER LAVA GOAL DOOR PAD`; loose overlays: `KEY BOX`.
Movement into `WALL` or a closed `DOOR` is blocked. Stepping into `LAVA` from dry
land **poisons** the agent: a 4-tick countdown that ticks down on every
transition and kills (reason `poison`) at zero — even back on dry land; staying
in the lava does not refresh it. A `BOX` in the target cell is **pushed** one
tile forward if the tile beyond is clear (sokoban rule), otherwise movement is
blocked. `PICK` takes a key on the agent's tile into inventory; `DROP` puts one
back; a box stays on the pad and is never picked. `USE` consumes a key and
opens the door anywhere. Success: stand on `GOAL` or have a `BOX` on a `PAD`.
Episode ends on goal, death, or `max_steps`.

## Rewards and why greedy K=1 is the weak baseline

Per step reward is shaped with a potential that falls with a *naive* distance
to goal:

```
r = -0.1  +  0.5 * (dist[old] - dist[new])
        (+0.5 picking a key, +5 opening the door, +10 goal, +10 box-on-pad, -10 death)
```

`dist` is a BFS over tiles passable by a casual walker that **ignores danger**:
lava tiles *are* walkable for `dist` and closed doors count as open. This is
deliberate:

* It gives greedy K=1 a real gradient to hill-climb down, so on plain mazes greedy
  is a strong baseline (exactly what PerfectModel-K1 must be).
* The gradient is **dishonest** exactly where imagination matters: greedy is
  lured *into* the lava shortcut by decreasing `dist`, walks into the trench,
  and dies 4 ticks later — the death is unobservable to K=1 and empirically
  saved by K=8, which sees the `-10` inside its horizon.
* Likewise greedy walks straight at the closed door (naive dist treats it as
  open) and can never win the `PICK (+0.5) -> USE (+5)` subgoal, while K=8
  sees both and plans the combo.

All of this is model-visible: rewards come from `env.step` and PerfectModel
reproduces them exactly, so the same quantity is optimized by every baseline.
This shaping is a *design decision*, documented here and in the README.

## Scenarios (all four solvable by a scripted BFS oracle)

| scenario | point |
|---|---|
| `goal_seek` | random 16x16 maze, reachable goal. Measures plain return/maze navigation. |
| `key_door` | door blocks the goal; key must be picked first. Greedy fails, K=8 succeeds. |
| `box_push` | sokoban-lite, one box onto a pad. Hallmark planning-only task. |
| `poisoned_shortcut` | short lava shortcut vs long safe path. The scientific punchline: K=1 *dies*, K=8 does not. |

Each has 20 fixed eval seeds (the shortcut world is identical on all seeds so
the punchline is stable; `goal_seek` builds a different maze per seed).

## World-model space

Both PerfectModel and learned models operate in **Obs space**, so the planner
is model-agnostic. `PerfectModel.imagine` *is* the env's pure transition: the
property test `test_perfect_model_matches_env.py` randomizes states/actions
and asserts byte-for-byte agreement. For planning, the PerfectModel also offers
an **obs-free core** (`imagine_core` / `imagine_rollout(with_obs=False)`) that
is byte-identical but skips materializing the 11x11 windows — the K-step
scorer uses it, cutting ~40% of per-decision wall time in the benchmark while
keying on the same cached true states.

The learned `TableModel` stores (obs-embedding, action) -> empirical
(next-obs, reward, done) counts from on-policy data and falls back to
"stay put" on unseen inputs. `ConvDynamics` is a tiny CNN that learns the
next 7x7 crop (with a 11x11 input margin so the one-cell world shift stays in
view), plus reward, done, and inventory — a few hundred thousand params, CPU
only.

## Metrics (automated by `eval.py`)

Per scenario x baseline, over the seeds: success rate, mean return, mean
steps to goal, deaths, **imagined-vs-real disagreement rate** (learned model:
does the dream match what the real sim did?), wall-clock per decision.
Outputs: `results/latest.json` + a Markdown table in `results/SUMMARY.md`.

An episode that stops improving its naive distance record for
`STUCK_WINDOW` decisions is terminated early and recorded as a stumble (a
spinning agent is a failed attempt, and the guard keeps `--quick` under two
minutes on CPU).

Read "imagination helped" = the table shows **K=8 beats greedy K=1** on the
tasks where the good action is not the immediate one (key_door, box_push),
and **K=8 dies strictly less** on poisoned_shortcut than K=1.

## Phases (build order, gated by tests)

A. grid physics + 4 scenarios + solvable-oracle tests
B. PerfectModel + shooting agent + eval table
C. play / rollout CLI + ascii/rgb
D. data collection + learned model + disagreement metric
E. README + configs + quick eval (`pixel-gym eval --quick < 2 min`)

## Non-goals (kept out of scope)

No 3D engine, no runtime cloud LLM in the core loop, no scraped assets, no
"AGI world model" claims, no rust/GPU hot paths for the MVP.