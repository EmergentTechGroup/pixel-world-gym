"""The pixel world environment: pure state transition + observation layer.

Every step is a pure function of ``(State, action)`` except for an explicit
RNG used only when a scenario enables stochastic slips (default: off).
``transition`` lives at module scope so a perfect world model can call the
exact same physics as the live environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pixel_world_gym.actions import Action, delta_of
from pixel_world_gym.grid import (
    Pos,
    State,
    Terrain,
    cell_code,
    distance_map,
    encode_items,
    in_bounds,
)

# Observation window sizes. Agents see a 7x7 crop; the 11x11 window includes a
# two-tile margin so a learned model can watch the world shift as the agent
# moves (one tile per move).
OBS_RADIUS = 3
OBS_CROP = 2 * OBS_RADIUS + 1  # 7
WINDOW_RADIUS = OBS_RADIUS + 2  # 5 -> 11x11 window
WINDOW_CROP = 2 * WINDOW_RADIUS + 1  # 11

STEP_COST = -0.1
SHAPING_GAIN = 0.5
REWARD_GOAL = 10.0
REWARD_DEATH = -10.0
REWARD_DOOR = 5.0
REWARD_PAD = 10.0
PICK_BONUS = 0.5  # small immediate reward for picking up a key (pushing against the move gradient)

OBS_CODE_COUNT = 10  # Terrain.* plus OUT sentinel
DIST_CLIP = 60  # cap for the dist observation channel

# Lava poisons rather than instantly kills: the naive distance map treats lava as
# walkable, so a greedy k=1 planner follows the "shortcut" into the trench and only
# dies a few ticks later (invisible at horizon 1) - exactly the far-field consequence
# a k=8 imagined rollout can see and avoid.
POISON_TICKS = 4


# --------------------------------------------------------------------------
# Observation
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Obs:
    """The per-timestep observation an agent/world-model works in.

    ``window`` is the 11x11 egocentric tile window (code ENUM values),
    ``crop`` its centered 7x7 slice, ``dist_window`` the naive distance-to-goal
    values (clipped) on the same window, and the scalars carry inventory, step,
    last reward, absolute position and door state. All fields are derived
    deterministically from a ``State``.
    """

    window: np.ndarray
    crop: np.ndarray
    dist_window: np.ndarray
    inventory: tuple[int, ...] = ()
    step: int = 0
    last_reward: float = 0.0
    pos: Pos = (0, 0)
    door_open: bool = False

    def tokenize(self) -> tuple[int, ...]:
        """Small integer key for tabular world models."""
        return (
            int(self.step),
            self.pos[0],
            self.pos[1],
            int(self.door_open),
            tuple(self.inventory),
            tuple(int(v) for v in self.window.ravel()),
        )

    def as_arrays(self) -> np.ndarray:
        """Stacked float channels for the conv world model.
        Shape (C, WH, WW): one-hot window codes + normalized dist channel.
        """
        n = OBS_CODE_COUNT
        onehot = np.zeros((n, self.window.shape[0], self.window.shape[1]))
        codes = self.window.astype(np.int64)
        code_clip = np.clip(codes, 0, n - 1)
        rows, cols = np.indices(codes.shape)
        onehot[code_clip.ravel(), rows.ravel(), cols.ravel()] = 1.0
        dist = (self.dist_window.astype(np.float32) / DIST_CLIP).reshape(
            1, self.window.shape[0], self.window.shape[1]
        )
        return np.concatenate([onehot, dist], axis=0).astype(np.float32)


def obs_from_state(
    state: State,
    dist: np.ndarray,
    *,
    radius: int = WINDOW_RADIUS,
    dist_clip: int = DIST_CLIP,
) -> Obs:
    size = 2 * radius + 1
    ar, ac = state.agent
    h, w = state.terrain.shape
    offs = np.arange(-radius, radius + 1)
    rows = offs[:, None] + ar
    cols = offs[None, :] + ac
    ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    rows_c = np.clip(rows, 0, h - 1)
    cols_c = np.clip(cols, 0, w - 1)
    codes = state.terrain[rows_c, cols_c].copy()
    # item overlays: borders of the window use the clip trick, so apply strictly
    for kind, poslist in state.items.items():
        for (pr, pc) in poslist:
            mask = ok & (rows == pr) & (cols == pc)
            codes[mask] = kind
    window = np.where(ok, codes, Terrain.OUT).astype(np.int8)
    raw_dist = dist[rows_c, cols_c]
    dist_window = np.where(ok, np.minimum(raw_dist, dist_clip), dist_clip).astype(np.int8)
    lo = radius - OBS_RADIUS
    hi = radius + OBS_RADIUS + 1
    crop = window[lo:hi, lo:hi].copy()
    return Obs(
        window=window,
        crop=crop,
        dist_window=dist_window,
        inventory=tuple(sorted(state.inventory)),
        step=state.step,
        last_reward=state.last_reward,
        pos=state.agent,
        door_open=state.door_open,
    )


# --------------------------------------------------------------------------
# Pure transition
# --------------------------------------------------------------------------
def _terminal(state: State) -> tuple[bool, str]:
    """(done, reason) for success/death conditions. Lava terminates only via
    the poison countdown in ``transition``, never by standing on it."""
    r, c = state.agent
    t = int(state.terrain[r, c]) if in_bounds(state.terrain, (r, c)) else Terrain.WALL
    if t == Terrain.GOAL:
        return True, "goal"
    items = state.items
    if Terrain.BOX in items:
        for (br, bc) in items[Terrain.BOX]:
            # treat a box sitting openly in the world (not on a wall) as reachable
            bt = int(state.terrain[br, bc]) if in_bounds(state.terrain, (br, bc)) else Terrain.WALL
            if bt == Terrain.PAD:
                return True, "box_on_pad"
    return False, ""


def _shape_reward(dist: np.ndarray, old: Pos, new: Pos) -> float:
    return SHAPING_GAIN * (float(dist[old]) - float(dist[new]))


def _movement_reward(old: Pos, new: Pos, dist: np.ndarray, terminal: str) -> float:
    r = STEP_COST + _shape_reward(dist, old, new)
    if terminal == "goal":
        r += REWARD_GOAL
    elif terminal == "lava":
        r += REWARD_DEATH
    elif terminal == "box_on_pad":
        r += REWARD_PAD
    return r


def _poison_next(state: State, target_lava: bool) -> tuple[int, bool]:
    """(next_poison_ticks, death_now) after one transition."""
    on_lava = int(state.terrain[state.agent]) == Terrain.LAVA
    if target_lava and not on_lava:
        return POISON_TICKS, False
    nxt = max(0, state.poisoned - 1) if state.poisoned else 0
    death = state.poisoned > 0 and nxt == 0
    return nxt, death


def _move(state: State, dist: np.ndarray, action: Action) -> tuple[State, float, bool, dict[str, Any]]:
    dr, dc = delta_of(action)
    old = state.agent
    nr, nc = old[0] + dr, old[1] + dc
    target = (nr, nc)
    if not in_bounds(state.terrain, target):
        poison, died = _poison_next(state, False)
        return state.copy_with(poisoned=poison), STEP_COST, died, {"blocked": "out_of_bounds", "reason": "poison" if died else ""}
    t = int(state.terrain[target])
    if t == Terrain.WALL or (t == Terrain.DOOR and not state.door_open):
        poison, died = _poison_next(state, False)
        return state.copy_with(poisoned=poison), STEP_COST, died, {"blocked": "wall_or_door", "reason": "poison" if died else ""}
    items = state.items
    boxes = items.get(Terrain.BOX, ())
    target_lava = t == Terrain.LAVA
    if target in boxes:
        # Try to push the box one tile further.
        beyond = (nr + dr, nc + dc)
        if not in_bounds(state.terrain, beyond):
            poison, died = _poison_next(state, False)
            return state.copy_with(poisoned=poison), STEP_COST, died, {"blocked": "box_wall", "reason": "poison" if died else ""}
        bt = int(state.terrain[beyond])
        if bt == Terrain.WALL or (bt == Terrain.DOOR and not state.door_open):
            poison, died = _poison_next(state, False)
            return state.copy_with(poisoned=poison), STEP_COST, died, {"blocked": "box_blocked", "reason": "poison" if died else ""}
        if beyond in boxes:
            poison, died = _poison_next(state, False)
            return state.copy_with(poisoned=poison), STEP_COST, died, {"blocked": "box_stacked", "reason": "poison" if died else ""}
        target_lava = False  # pushing never lands the agent on lava
        new_boxes = tuple(b for b in boxes if b != target) + (beyond,)
        items = {**items, Terrain.BOX: tuple(sorted(new_boxes))}
    poison, died = _poison_next(state, target_lava)
    next_state = state.copy_with(agent=target, items=items, last_reward=0.0, poisoned=poison)
    if died:
        done, reason = True, "poison"
    else:
        done, reason = _terminal(next_state)
    if reason == "goal" or reason == "box_on_pad":
        reward = _movement_reward(old, target, dist, reason)
    elif reason == "poison":
        reward = STEP_COST + _shape_reward(dist, old, target) + REWARD_DEATH
    else:
        reward = STEP_COST + _shape_reward(dist, old, target)
    info: dict[str, Any] = {"pushed": True} if target in state.items.get(Terrain.BOX, ()) else {}
    info["reason"] = reason
    return next_state, reward, done, info


def transition(
    state: State, action: Action, dist: np.ndarray, rng: np.random.Generator | None = None
) -> tuple[State, float, bool, dict[str, Any]]:
    """Pure step: returns (next_state, reward, done, info).

    ``dist`` is the precomputed naive distance map used for reward shaping, and
    ``rng`` is only consulted when a scenario turns on stochastic slips
    (default deterministic).
    """
    if action == Action.N or action == Action.S or action == Action.E or action == Action.W:
        return _move(state, dist, action)

    if action == Action.WAIT:
        poison, died = _poison_next(state, False)
        nxt = state.copy_with(poisoned=poison)
        if died:
            return nxt, STEP_COST + REWARD_DEATH, True, {"reason": "poison"}
        return nxt, STEP_COST, False, {"reason": ""}

    if action == Action.PICK:
        items = state.items
        keys = items.get(Terrain.KEY, ())
        if state.agent in keys:
            new_keys = tuple(k for k in keys if k != state.agent)
            new_items = {**items}
            if new_keys:
                new_items[Terrain.KEY] = tuple(sorted(new_keys))
            else:
                new_items.pop(Terrain.KEY, None)
            inv = tuple(sorted(state.inventory) + [Terrain.KEY])
            poison, died = _poison_next(state, False)
            nxt = state.copy_with(items=new_items, inventory=inv, poisoned=poison)
            if died:
                return nxt, PICK_BONUS + STEP_COST + REWARD_DEATH, True, {"picked": True, "reason": "poison"}
            return nxt, PICK_BONUS + STEP_COST, False, {"picked": True}
        poison, died = _poison_next(state, False)
        nxt = state.copy_with(poisoned=poison)
        if died:
            return nxt, STEP_COST + REWARD_DEATH, True, {"picked": False, "reason": "poison"}
        return nxt, STEP_COST, False, {"picked": False}

    if action == Action.DROP:
        if Terrain.KEY in state.inventory:
            items = state.items
            keys = set(items.get(Terrain.KEY, ()))
            if state.agent not in keys:
                keys.add(state.agent)
                new_items = {**items, Terrain.KEY: tuple(sorted(keys))}
                inv = tuple(k for k in state.inventory if k != Terrain.KEY)
                poison, died = _poison_next(state, False)
                nxt = state.copy_with(items=new_items, inventory=inv, poisoned=poison)
                if died:
                    return nxt, STEP_COST + REWARD_DEATH, True, {"dropped": True, "reason": "poison"}
                return nxt, STEP_COST, False, {"dropped": True}
        poison, died = _poison_next(state, False)
        nxt = state.copy_with(poisoned=poison)
        if died:
            return nxt, STEP_COST + REWARD_DEATH, True, {"dropped": False, "reason": "poison"}
        return nxt, STEP_COST, False, {"dropped": False}

    if action == Action.USE:
        has_door = bool(np.any(state.terrain == Terrain.DOOR))
        if has_door and not state.door_open and Terrain.KEY in state.inventory:
            inv = tuple(k for k in state.inventory if k != Terrain.KEY)
            poison, died = _poison_next(state, False)
            nxt = state.copy_with(door_open=True, inventory=inv, poisoned=poison)
            if died:
                return nxt, REWARD_DOOR + STEP_COST + REWARD_DEATH, True, {"open": True, "reason": "poison"}
            return nxt, REWARD_DOOR + STEP_COST, False, {"open": True}
        poison, died = _poison_next(state, False)
        nxt = state.copy_with(poisoned=poison)
        if died:
            return nxt, STEP_COST + REWARD_DEATH, True, {"open": False, "reason": "poison"}
        return nxt, STEP_COST, False, {"open": False}

    raise ValueError(f"unknown action {action!r}")


# --------------------------------------------------------------------------
# Environment wrapper
# --------------------------------------------------------------------------
@dataclass
class EnvSpec:
    name: str
    width: int
    height: int
    max_steps: int = 200
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class Env:
    """Mutable wrapper around the pure transition function.

    ``Env`` owns the live episode state (``self.state``), the distance map and
    the demonstration start. Creating a second ``Env`` from the same spec and
    seed reproduces the same world exactly.
    """

    def __init__(self, spec: EnvSpec, terrian_painter: Any = None) -> None:
        self.spec = spec
        self.view_radius = OBS_RADIUS
        self._dist: np.ndarray | None = None
        self.state: State | None = None
        self._rng: np.random.Generator | None = None
        self.start: Pos = (0, 0)
        self.goals: list[Pos] = []
        self._silent = False

    def build(
        self,
        terrain: np.ndarray,
        start: Pos,
        goals: list[Pos],
        items: dict[int, tuple[Pos, ...]] | None = None,
        *,
        door: Pos | None = None,
        seed: int | None = None,
    ) -> None:
        """Finish construction with the world raw data (scenario factories call this)."""
        self._dist = distance_map(terrain, goals)
        self.goals = list(goals)
        self.start = start
        self.rng_seed = seed if seed is not None else self.spec.seed
        self._reset_state(terrain, start, items)

    def _reset_state(
        self,
        terrain: np.ndarray,
        start: Pos,
        items: dict[int, tuple[Pos, ...]] | None,
    ) -> None:
        self._terrain0 = terrain
        self._items0 = encode_items(items or {})
        self._start0 = start

    def reset(self, seed: int | None = None) -> Obs:
        self._rng = np.random.default_rng(seed if seed is not None else self.rng_seed)
        state = State(terrain=self._terrain0, agent=self._start0, items=self._items0, step=0)
        return self.set_state(state)

    def set_state(self, state: State) -> Obs:
        self.state = state
        return self.observe(state)

    def observe(self, state: State) -> Obs:
        return obs_from_state(state, self.dist)

    @property
    def dist(self) -> np.ndarray:
        if self._dist is None:
            raise RuntimeError("env not built")
        return self._dist

    def step(self, action: Action | int) -> tuple[Obs, float, bool, dict[str, Any]]:
        if self.state is None:
            raise RuntimeError("env not reset")
        a = Action(action)
        next_state, reward, done, info = transition(self.state, a, self.dist, self._rng)
        next_state = next_state.copy_with(step=self.state.step + 1, last_reward=reward)
        if not done and next_state.step >= self.spec.max_steps:
            done = True
            info = {**info, "reason": "timeout"}
        self.state = next_state
        return self.observe(next_state), reward, done, info

    def legal_actions(self, state: State | None = None) -> tuple[Action, ...]:
        s = state if state is not None else self.state
        if s is None:
            return ()
        return tuple(Action)

    def clone(self) -> "Env":
        """Independent copy (identical world) used by the PerfectModel."""
        other = Env.__new__(Env)
        other.spec = self.spec
        other.view_radius = self.view_radius
        other._dist = self._dist
        other.state = self.state
        other._rng = self._rng
        other.start = self.start
        other.goals = self.goals
        other._terrain0 = self._terrain0
        other._items0 = self._items0
        other._start0 = self._start0
        return other

    def word_stamp(self) -> dict[str, Any]:
        return {"name": self.spec.name, "seed": self.spec.seed, "max_steps": self.spec.max_steps}

    def state_height(self) -> int:
        return self._terrain0.shape[0]