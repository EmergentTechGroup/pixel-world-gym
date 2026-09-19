"""Human play (Phase C): walk around a scenario with WASD keys.

    python -m pixel_world_gym.play --scenario key_door --seed 0

Keys: w=move up, s=down, a=left, d=right, space=wait, p=pick, o=drop,
u=use, q=quit. The world is printed as ASCII every step; a yellow dream
frame shows what the PerfectModel imagines for the next step.
"""

from __future__ import annotations

from pathlib import Path

import typer

from pixel_world_gym.actions import Action
from pixel_world_gym.agent.tools import Session
from pixel_world_gym.config import Config, load_config
from pixel_world_gym.render import ascii_frame, to_ascii
from pixel_world_gym.scenarios import make_env
from pixel_world_gym.world_model.perfect import PerfectModel

app = typer.Typer(help="Play a scenario as a human, using the same tools an agent has.")

KEYS = {
    "w": Action.N,
    "s": Action.S,
    "d": Action.E,
    "a": Action.W,
    " ": Action.WAIT,
    "p": Action.PICK,
    "o": Action.DROP,
    "u": Action.USE,
    "q": None,
}


def _read_key() -> str:
    try:
        import sys
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        return ch.lower()
    except Exception:
        return input("action (wasd/space/p/o/u/q): ").strip().lower()


@app.command()
def play(
    scenario: str = typer.Option("key_door", "--scenario", "-s"),
    seed: int = typer.Option(0, "--seed"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Interactively play a scenario (wasd to move, p/o/u items, q to quit)."""
    cfg = load_config(config)
    env = make_env(scenario, seed)
    model = PerfectModel(env)
    session = Session(env=env, model=model, gamma=cfg.gamma)
    session.reset(seed)
    typer.echo(to_ascii(env))
    typer.echo("controls: w/s/a/d move, space=wait, p=pick, o=drop, u=use, q=quit")
    while True:
        key = _read_key()
        if key is None or key == "q":
            typer.echo("bye")
            break
        action = KEYS.get(key)
        if action is None:
            typer.echo(f"unknown key {key!r}")
            continue
        out = session.act(action)
        reward, done, info = out["reward"], out["done"], out["info"]
        typer.echo(ascii_frame(env, env.state, int(action), reward, env.state.step))
        if done:
            typer.echo(f"\nFINAL: {info.get('reason', 'done')}  (loss total: all)")
            break


if __name__ == "__main__":  # pragma: no cover
    app()