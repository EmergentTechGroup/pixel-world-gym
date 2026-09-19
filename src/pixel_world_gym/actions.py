"""Discrete action space for Pixel World Gym."""

from __future__ import annotations

from enum import IntEnum

MOVE_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0),  # N
    1: (1, 0),  # S
    2: (0, 1),  # E
    3: (0, -1),  # W
}


class Action(IntEnum):
    N = 0
    S = 1
    E = 2
    W = 3
    WAIT = 4
    PICK = 5
    DROP = 6
    USE = 7


ACTION_NAMES: dict[int, str] = {a: a.name for a in Action}
MOVE_ACTIONS: tuple[Action, ...] = (Action.N, Action.S, Action.E, Action.W)

ALL_ACTIONS: tuple[Action, ...] = tuple(Action)


def is_move(action: Action) -> bool:
    """Return True if the action moves the agent one tile."""
    return int(action) in MOVE_DELTAS


def delta_of(action: Action) -> tuple[int, int]:
    """Return the (row, col) delta of a move action (degenerate otherwise)."""
    return MOVE_DELTAS[int(action)]


def action_names() -> str:
    return ", ".join(f"{int(a)}:{a.name}" for a in Action)