"""Grid types and pure helpers for the Pixel World Gym."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

Pos = tuple[int, int]


class Terrain:
    # Cell terrain codes (also used for overlays rendered in observations).
    EMPTY = 0
    WALL = 1
    WATER = 2
    LAVA = 3
    GOAL = 4
    DOOR = 5
    PAD = 8
    # Overlay/item codes (stored on top of terrain in observations/renders).
    KEY = 6
    BOX = 7
    OUT = 9  # out-of-bounds sentinel used in egocentric windows


# Overlay item codes that can sit loose on a tile.
ITEM_CODES = (Terrain.KEY, Terrain.BOX)

# Codes accepted when painting tile maps (visible to world construction).
PAINT_CODES: frozenset[int] = frozenset(
    {
        Terrain.EMPTY,
        Terrain.WALL,
        Terrain.WATER,
        Terrain.LAVA,
        Terrain.GOAL,
        Terrain.DOOR,
        Terrain.PAD,
        Terrain.KEY,
        Terrain.BOX,
    }
)

# Terrain that blocks a moving agent (boxes are handled separately as items).
BLOCKING_TERRAIN = frozenset({Terrain.WALL, Terrain.DOOR})


def in_bounds(terrain: np.ndarray, pos: Pos) -> bool:
    h, w = terrain.shape
    r, c = pos
    return 0 <= r < h and 0 <= c < w


def cell_code(terrain: np.ndarray, items: dict[int, tuple[Pos, ...]], pos: Pos) -> int:
    """Coded value of a tile as a model/agent sees it.

    An overlay item (KEY/BOX) dominates the bare terrain code so a single
    integer channel can express both. Out-of-bounds is the OUT sentinel.
    """
    r, c = pos
    h, w = terrain.shape
    if not (0 <= r < h and 0 <= c < w):
        return Terrain.OUT
    if Terrain.BOX in items and pos in items[Terrain.BOX]:
        return Terrain.BOX
    if Terrain.KEY in items and pos in items[Terrain.KEY]:
        return Terrain.KEY
    return int(terrain[r, c])


def is_passable_terrain(terrain: np.ndarray, pos: Pos, door_open: bool) -> bool:
    """True when a moving agent may stand on the tile's terrain."""
    if not in_bounds(terrain, pos):
        return False
    t = int(terrain[pos])
    if t == Terrain.WALL:
        return False
    if t == Terrain.DOOR and not door_open:
        return False
    return True


def distance_map(
    terrain: np.ndarray,
    goals: list[Pos],
    *,
    danger_walkable: bool = True,
    door_walkable: bool = True,
) -> np.ndarray:
    """Multi-source BFS distance from any goal tile.

    ``danger_walkable=True`` deliberately treats LAVA as walkable and
    ``door_walkable=True`` treats closed doors as open: this is the *naive*
    distance that makes greedy k=1 shortsighted on purpose. Walls and
    out-of-bounds are always blocking. Unreachable tiles get a large value.
    """
    h, w = terrain.shape
    dist = np.full((h, w), np.iinfo(np.uint16).max, dtype=np.uint16)
    from collections import deque

    queue: deque[Pos] = deque()
    for (gr, gc) in goals:
        if 0 <= gr < h and 0 <= gc < w:
            dist[gr, gc] = 0
            queue.append((gr, gc))

    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            t = int(terrain[nr, nc])
            if t == Terrain.WALL:
                continue
            if t == Terrain.DOOR and not door_walkable:
                continue
            if t == Terrain.LAVA and not danger_walkable:
                continue
            if dist[nr, nc] != np.iinfo(np.uint16).max:
                continue
            dist[nr, nc] = dist[r, c] + 1
            queue.append((nr, nc))
    return dist


def iter_neighbors(pos: Pos) -> Iterator[Pos]:
    r, c = pos
    yield (r - 1, c)
    yield (r + 1, c)
    yield (r, c + 1)
    yield (r, c - 1)


# ASCII glyphs for rendering (lowercase where not a wall, for contrast).
GLYPH: dict[int, str] = {
    Terrain.EMPTY: ".",
    Terrain.WALL: "#",
    Terrain.WATER: "~",
    Terrain.LAVA: "!",
    Terrain.GOAL: "G",
    Terrain.DOOR: "D",
    Terrain.KEY: "k",
    Terrain.BOX: "B",
    Terrain.PAD: "P",
    Terrain.OUT: " ",
}


def tile_glyph(
    terrain: np.ndarray,
    items: dict[int, tuple[Pos, ...]],
    pos: Pos,
    agent: Pos | None = None,
) -> str:
    if pos == agent:
        return "@"
    if Terrain.BOX in items and pos in items[Terrain.BOX]:
        return "B"
    if Terrain.KEY in items and pos in items[Terrain.KEY]:
        return "k"
    if not in_bounds(terrain, pos):
        return " "
    return GLYPH.get(int(terrain[pos]), "?")


def encode_items(items: dict[int, tuple[Pos, ...]]) -> dict[int, tuple[Pos, ...]]:
    return {k: tuple(sorted(v, key=lambda p: (p[0], p[1]))) for k, v in items.items()}


@dataclass(frozen=True)
class State:
    """The immutable, pure-function representation of the world."""

    terrain: np.ndarray
    agent: Pos
    items: dict[int, tuple[Pos, ...]]
    inventory: tuple[int, ...] = ()
    door_open: bool = False
    poisoned: int = 0  # ticks of poison until death; set positive by lava
    step: int = 0
    last_reward: float = 0.0

    def copy_with(
        self,
        *,
        agent: Pos | None = None,
        items: dict[int, tuple[Pos, ...]] | None = None,
        inventory: tuple[int, ...] | None = None,
        door_open: bool | None = None,
        poisoned: int | None = None,
        step: int | None = None,
        last_reward: float | None = None,
    ) -> "State":
        return State(
            terrain=self.terrain,
            agent=self.agent if agent is None else agent,
            items=encode_items(self.items if items is None else items),
            inventory=self.inventory if inventory is None else inventory,
            door_open=self.door_open if door_open is None else door_open,
            poisoned=self.poisoned if poisoned is None else poisoned,
            step=self.step if step is None else step,
            last_reward=self.last_reward if last_reward is None else last_reward,
        )