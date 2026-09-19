"""Headless rendering: ASCII text and an HxWx3 RGB array, plus a tiny GIF writer."""

from __future__ import annotations

from io import BytesIO
from typing import Iterable

import numpy as np
from PIL import Image

from pixel_world_gym.actions import ACTION_NAMES
from pixel_world_gym.env import Env
from pixel_world_gym.grid import State, Terrain, tile_glyph

# RGB colors (uint8) per coded tile.
COLORS: dict[int, tuple[int, int, int]] = {
    Terrain.EMPTY: (45, 45, 50),
    Terrain.WALL: (95, 95, 110),
    Terrain.WATER: (40, 90, 170),
    Terrain.LAVA: (225, 80, 25),
    Terrain.GOAL: (45, 200, 90),
    Terrain.DOOR: (150, 105, 65),
    Terrain.KEY: (235, 220, 70),
    Terrain.BOX: (170, 125, 65),
    Terrain.PAD: (190, 70, 190),
    Terrain.OUT: (10, 10, 12),
}
AGENT_COLOR = (250, 250, 250)


def to_ascii(env: Env, state: State | None = None) -> str:
    """ASCII rendering of the whole world (agent shown as '@')."""
    state = state if state is not None else env.state
    if state is None:
        return ""
    rows = []
    for r in range(state.terrain.shape[0]):
        row = "".join(tile_glyph(state.terrain, state.items, (r, c), state.agent) for c in range(state.terrain.shape[1]))
        rows.append(row)
    return "\n".join(rows)


def to_rgb(env: Env, state: State | None = None) -> np.ndarray:
    """Render the world as an HxWx3 uint8 array."""
    state = state if state is not None else env.state
    if state is None:
        height = int(getattr(env, "_terrain0", np.zeros((1, 1))).shape[0])
        width = int(getattr(env, "_terrain0", np.zeros((1, 1))).shape[1])
        return np.zeros((height, width, 3), dtype=np.uint8)
    h, w = state.terrain.shape
    rgb = np.full((h, w, 3), COLORS[Terrain.EMPTY], dtype=np.uint8)
    for r in range(h):
        for c in range(w):
            if r == state.agent[0] and c == state.agent[1]:
                rgb[r, c] = AGENT_COLOR
            elif Terrain.BOX in state.items and (r, c) in state.items[Terrain.BOX]:
                rgb[r, c] = COLORS[Terrain.BOX]
            elif Terrain.KEY in state.items and (r, c) in state.items[Terrain.KEY]:
                rgb[r, c] = COLORS[Terrain.KEY]
            else:
                rgb[r, c] = COLORS.get(int(state.terrain[r, c]), COLORS[Terrain.EMPTY])
    return rgb


def rgb_bytes(rgb: np.ndarray) -> bytes:
    """PNG bytes of one RGB frame."""
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def save_gif(frames: Iterable[np.ndarray], path: str, *, scale: int = 8, duration_ms: int = 120) -> None:
    """Animate RGB frames to a GIF using Pillow (already a dependency)."""
    images = []
    for frame in frames:
        img = Image.fromarray(frame)
        if scale != 1:
            img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
        images.append(img.convert("P"))
    images[0].save(path, save_all=True, append_images=images[1:], duration=duration_ms, loop=0)


def ascii_frame(env: Env, state: State, action: int | None, reward: float, step: int) -> str:
    """One annotated playframe (world + status line)."""
    head = f"step {step}  reward {reward:+.3f}"
    if action is not None:
        head += f"  last action: {ACTION_NAMES[action]}"
    return head + "\n" + to_ascii(env, state)