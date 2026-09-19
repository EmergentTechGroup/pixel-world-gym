"""Scenario factories: build an ``Env`` world for each scenario and seed.

The four MVP scenarios are deterministic functions of ``(name, seed)`` and are
verified at construction time to be solvable by a scripted BFS oracle, so an
unsolvable seed raises immediately instead of failing silently at eval time.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from pixel_world_gym.actions import Action
from pixel_world_gym.env import Env, EnvSpec, transition
from pixel_world_gym.grid import (
    Pos,
    State,
    Terrain,
    distance_map,
    encode_items,
    in_bounds,
)

EVAL_SEEDS: dict[str, list[int]] = {
    "goal_seek": list(range(20)),
    "key_door": list(range(20)),
    "box_push": list(range(20)),
    "poisoned_shortcut": list(range(20)),
}
SCENARIOS: tuple[str, ...] = tuple(EVAL_SEEDS)
MAZE_SIZE = 16
MAX_STEPS = 200


class ScenarioBuildError(RuntimeError):
    """Raised when a generated world is not solvable by the BFS oracle."""


# ---------------------------------------------------------------------------
# Grid builder helpers
# ---------------------------------------------------------------------------
class GridBuilder:
    """Mutable tile-painting helper; the resulting array is immutable later."""

    def __init__(self, h: int, w: int) -> None:
        self.terrain = np.full((h, w), Terrain.EMPTY, dtype=np.int8)

    def rect(self, r0: int, c0: int, r1: int, c1: int, code: int) -> "GridBuilder":
        self.terrain[r0 : r1 + 1, c0 : c1 + 1] = code
        return self

    def hline(self, r: int, c0: int, c1: int, code: int) -> "GridBuilder":
        self.terrain[r, c0 : c1 + 1] = code
        return self

    def vline(self, c: int, r0: int, r1: int, code: int) -> "GridBuilder":
        self.terrain[r0 : r1 + 1, c] = code
        return self

    def border(self) -> "GridBuilder":
        self.rect(0, 0, self.terrain.shape[0] - 1, 0, Terrain.WALL)
        self.rect(
            0,
            self.terrain.shape[1] - 1,
            self.terrain.shape[0] - 1,
            self.terrain.shape[1] - 1,
            Terrain.WALL,
        )
        self.hline(0, 0, self.terrain.shape[1] - 1, Terrain.WALL)
        self.hline(self.terrain.shape[0] - 1, 0, self.terrain.shape[1] - 1, Terrain.WALL)
        return self


# ---------------------------------------------------------------------------
# Oracle: scripted BFS solver over abstract state
# ---------------------------------------------------------------------------
def _status_of(terrain: np.ndarray, state: State) -> str:
    if not in_bounds(terrain, state.agent):
        return "lava"
    r, c = state.agent
    t = int(terrain[r, c])
    if t == Terrain.LAVA:
        return "lava"
    if t == Terrain.GOAL:
        return "goal"
    for (br, bc) in state.items.get(Terrain.BOX, ()):
        if in_bounds(terrain, (br, bc)) and int(terrain[br, bc]) == Terrain.PAD:
            return "box_on_pad"
    return ""


def solve_steps(
    terrain: np.ndarray,
    start: Pos,
    goals: list[Pos],
    items: dict[int, tuple[Pos, ...]] | None = None,
    max_depth: int = 400,
) -> int | None:
    """Shortest successful plan length for a world, or None if unsolvable.

    Searches over (agent, inventory, door_open, boxes) driving the exact
    deterministic physics of ``transition``, so the oracle and the real env can
    never disagree about what is solvable. Sufficient for our tiny puzzles.
    """
    items = encode_items(items or {})
    dist = distance_map(terrain, goals)
    start_state = State(terrain=terrain, agent=start, items=items, door_open=False)
    seen: set[tuple] = {
        (start, (), False, tuple(sorted(items.get(Terrain.BOX, ()))))
    }
    frontier: deque[tuple[State, int]] = deque([(start_state, 0)])
    moves = (Action.N, Action.S, Action.E, Action.W, Action.PICK, Action.USE)
    while frontier:
        state, depth = frontier.popleft()
        if depth >= max_depth:
            continue
        for a in moves:
            nxt, _reward, _done, _info = transition(state, a, dist)
            key = (
                nxt.agent,
                tuple(sorted(nxt.inventory)),
                nxt.door_open,
                tuple(sorted(nxt.items.get(Terrain.BOX, ()))),
            )
            if key in seen:
                continue
            status = _status_of(terrain, nxt)
            if status in ("goal", "box_on_pad"):
                return depth + 1
            if status == "lava":
                continue
            seen.add(key)
            frontier.append((nxt, depth + 1))
    return None


# ---------------------------------------------------------------------------
# Scenario 1: goal_seek -- random maze, every cell reachable
# ---------------------------------------------------------------------------
def _maze_goal_seek(seed: int) -> tuple[np.ndarray, Pos, list[Pos]]:
    """Recursive-backtracking maze on the odd lattice of a 16x16 tile grid."""
    rng = np.random.default_rng(seed)
    n = MAZE_SIZE
    terrain = np.full((n, n), Terrain.WALL, dtype=np.int8)
    visited: set[Pos] = set()
    stack: list[Pos] = []
    terrain[1, 1] = Terrain.EMPTY
    visited.add((1, 1))
    stack.append((1, 1))
    dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]
    while stack:
        r, c = stack[-1]
        rng.shuffle(dirs)
        moved = False
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in visited:
                terrain[r + dr // 2, c + dc // 2] = Terrain.EMPTY
                terrain[nr, nc] = Terrain.EMPTY
                visited.add((nr, nc))
                stack.append((nr, nc))
                moved = True
                break
        if not moved:
            stack.pop()
    candidates = [(r, c) for r in range(1, n, 2) for c in range(1, n, 2)]
    goal_i = (seed * 37) % len(candidates)
    goal = candidates[goal_i]
    start_i = (goal_i + 15) % len(candidates)  # usually far from the goal
    start = candidates[start_i]
    terrain[goal] = Terrain.GOAL
    return terrain, start, [goal]


# ---------------------------------------------------------------------------
# Scenario 2: key_door
# ---------------------------------------------------------------------------
def _maze_key_door(seed: int) -> tuple[np.ndarray, Pos, list[Pos], dict[int, tuple[Pos, ...]]]:
    """A closed door on the only east-west line, with its key ON the approach path.

    The naive distance treats the closed door as open, so the greedy line runs
    straight east through the door and stalls against it forever. The key cell
    (2,4) is a cell the greedy line *passes over* without stopping. A planner
    with an 8-step horizon sees the +5 door reward behind a PICK + USE pair and
    grabs the key before reaching the door.
    """
    rng = np.random.default_rng(1000 + seed)
    h, w = 10, 14
    g = GridBuilder(h, w).border()
    g.vline(6, 1, h - 2, Terrain.WALL)
    g.terrain[2, 6] = Terrain.DOOR
    # little walls (varying per seed) so the greedy line is not dead simple
    g.terrain[2, 3] = Terrain.WALL
    g.terrain[4, 3] = Terrain.WALL
    g.terrain[7, 4] = Terrain.WALL
    if seed % 3 == 1:
        g.terrain[5, 2] = Terrain.WALL
    if seed % 3 == 2:
        g.terrain[6, 3] = Terrain.WALL
    # the key sits ON the naive route to the door
    items: dict[int, tuple[Pos, ...]] = {Terrain.KEY: ((2, 4),)}
    start = (1, 1)
    goal = (h - 2, w - 2)
    g.terrain[goal] = Terrain.GOAL
    # right-room islands
    g.terrain[2, 8] = Terrain.WALL
    g.terrain[5, 9] = Terrain.WALL
    g.terrain[7, 8] = Terrain.WALL
    return g.terrain, start, [goal], encode_items(items)


# ---------------------------------------------------------------------------
# Scenario 3: box_push -- tiny sokoban, generated and oracle-verified
# ---------------------------------------------------------------------------
def _maze_box_push(seed: int) -> tuple[np.ndarray, Pos, list[Pos], dict[int, tuple[Pos, ...]]]:
    """One box + one pad in a small room; rely on the oracle to guarantee solvability.

    Deterministic per seed: we try random (pad, box, start) placements (plus a
    sprinkle of interior pillars) until the BFS oracle finds a solution plan.
    """
    rng = np.random.default_rng(5000 + seed)
    h = w = 6
    for attempt in range(400):
        g = GridBuilder(h, w).border()
        interior = [(r, c) for r in range(1, h - 1) for c in range(1, w - 1)]
        # occasional pillars make some puzzles meaningful (an L-turn or a detour)
        if attempt % 3 == 1:
            for _ in range(2):
                pr, pc = interior[rng.integers(0, len(interior))]
                if g.terrain[pr, pc] == Terrain.EMPTY and not (1 <= pr <= h - 2 and pc in (1, w - 2)):
                    g.terrain[pr, pc] = Terrain.WALL
        open_cells = [(r, c) for r in range(1, h - 1) for c in range(1, w - 1) if g.terrain[r, c] == Terrain.EMPTY]
        if len(open_cells) < 8:
            continue
        pad = tuple(open_cells[rng.integers(0, len(open_cells))])
        g.terrain[pad] = Terrain.PAD
        boxes = [p for p in open_cells if p != pad]
        box = tuple(boxes[rng.integers(0, len(boxes))])
        starts = [p for p in open_cells if p != pad and p != box]
        start = tuple(starts[rng.integers(0, len(starts))])
        items = {Terrain.BOX: (box,)}
        goals = [pad]
        if solve_steps(g.terrain, start, goals, items) is not None:
            return g.terrain, start, [pad], encode_items(items)
    raise ScenarioBuildError(f"box_push seed {seed}: could not generate a solvable level")


# ---------------------------------------------------------------------------
# Scenario 4: poisoned_shortcut
# ---------------------------------------------------------------------------
def _maze_poisoned() -> tuple[np.ndarray, Pos, list[Pos]]:
    """A lava trench that naive distance treats as the *short* way home.

    Start bottom-left, goal top-right. The lava trench runs across row 3, and
    the naive BFS distance (which treats lava as walkable) makes "straight east
    through the trench" strictly shorter than the safe route around its far
    end. Greedy k=1 therefore marches into the trench and the delayed poison
    kills it a few ticks later - a consequence it cannot see at horizon 1.
    k=8 rollouts see the death inside the trench and take the safe detour.
    """
    h, w = 9, 16
    g = GridBuilder(h, w).border()
    # trench gullet: the naive-shortest line runs through it
    g.hline(3, 5, 13, Terrain.LAVA)
    # spurs that keep every ascent off the trench strictly longer
    g.terrain[1, 5] = Terrain.WALL
    g.terrain[2, 4] = Terrain.WALL
    g.terrain[2, 12] = Terrain.WALL
    g.terrain[4, 4] = Terrain.WALL
    g.terrain[4, 9] = Terrain.WALL
    g.terrain[5, 10] = Terrain.WALL
    g.terrain[7, 9] = Terrain.WALL
    g.terrain[7, 13] = Terrain.WALL
    start = (7, 1)
    goal = (2, 13)
    g.terrain[goal] = Terrain.GOAL
    return g.terrain, start, [goal]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def _build(name: str, seed: int):
    if name == "goal_seek":
        terrain, start, goals = _maze_goal_seek(seed)
        items = {}
    elif name == "key_door":
        terrain, start, goals, items = _maze_key_door(seed)
    elif name == "box_push":
        terrain, start, goals, items = _maze_box_push(seed)
    elif name == "poisoned_shortcut":
        terrain, start, goals = _maze_poisoned()
        items = {}
    else:  # pragma: no cover
        raise ValueError(f"unknown scenario {name!r}")
    return terrain, start, goals, encode_items(items)


def make_env(name: str, seed: int = 0, spec_overrides: dict[str, Any] | None = None) -> Env:
    """Return a new Env for scenario ``name``/``seed``, verified solvable."""
    name = name.strip()
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; have {SCENARIOS}")
    terrain, start, goals, items = _build(name, seed)
    extra = dict(spec_overrides or {})
    spec = EnvSpec(
        name=name,
        width=int(terrain.shape[1]),
        height=int(terrain.shape[0]),
        max_steps=int(extra.pop("max_steps", MAX_STEPS)),
        seed=int(seed),
        extra=extra,
    )
    env = Env(spec)
    env.build(terrain, start, goals, items, seed=int(seed))
    steps = solve_steps(terrain, start, goals, items)
    if steps is None:
        raise ScenarioBuildError(f"{name} seed {seed}: unsolvable by oracle")
    return env