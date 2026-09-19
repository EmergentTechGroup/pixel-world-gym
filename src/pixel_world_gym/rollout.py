"""Autonomous rollout with optional GIF/PNG export (Phase C).

    python -m pixel_world_gym.rollout --agent shooting --k 8 --save gif

Runs one episode under an agent (random / greedy / shooting), streams ASCII
frames, and can write a GIF of RGB frames to disk (Pillow, no extra deps) or a
list of PNG frames to a directory.
"""

from __future__ import annotations

from pathlib import Path

import typer

from pixel_world_gym.actions import Action
from pixel_world_gym.agent.random import RandomAgent
from pixel_world_gym.agent.tools import Session
from pixel_world_gym.config import Config, load_config
from pixel_world_gym.eval import run_episode
from pixel_world_gym.render import rgb_bytes, save_gif, to_rgb
from pixel_world_gym.scenarios import make_env
from pixel_world_gym.world_model.perfect import PerfectModel

app = typer.Typer(help="Run one autonomous episode and optionally export frames.")


@app.command("rollout")
def rollout(
    scenario: str = typer.Option("goal_seek", "--scenario", "-s"),
    seed: int = typer.Option(0, "--seed"),
    agent: str = typer.Option("shooting", "--agent", help="random | greedy | shooting"),
    k: int = typer.Option(8, "--k"),
    n_shots: int = typer.Option(48, "--n"),
    save: str | None = typer.Option(None, "--save", help="gif (GIF file) or <dir> (PNG frames)"),
    config: Path | None = typer.Option(None, "--config"),
    quiet: bool = typer.Option(False, "--quiet"),
) -> None:
    """Run one episode and (optionally) export frames to a GIF or PNG directory."""
    cfg = load_config(config)
    env = make_env(scenario, seed)
    perfect = PerfectModel(env)
    session = Session(env=env, model=perfect, gamma=cfg.gamma)
    session.reset(seed)

    if agent == "random":
        model = RandomAgent(session, seed=seed)
    elif agent == "greedy":
        from pixel_world_gym.agent.greedy import GreedyAgent

        model = GreedyAgent(session, perfect)
    elif agent == "shooting":
        from pixel_world_gym.agent.shooting import ShootingAgent

        model = ShootingAgent(session, perfect, k=k, n_shots=n_shots, gamma=cfg.gamma, seed=seed)
    else:
        raise typer.BadParameter(f"unknown agent {agent!r}")

    frames: list = []
    if save:
        frames.append(to_rgb(env))
    ret = 0.0
    factor = 1.0
    step = 0
    terminal = ""
    import time

    t0 = time.perf_counter()
    while not terminal:
        action: Action = model.choose_action()
        out = session.act(action)
        reward, done, info = out["reward"], out["done"], out["info"]
        if not quiet:
            typer.echo(f"step {env.state.step:>3}  a={Action(action).name:<4} r={reward:+.3f}")
        if save:
            frames.append(to_rgb(env))
        ret += factor * reward
        factor *= cfg.gamma
        step += 1
        if done:
            terminal = info.get("reason", "done")
        elif step >= env.spec.max_steps:
            terminal = "timeout"
    elapsed = time.perf_counter() - t0

    success = terminal in ("goal", "box_on_pad")
    typer.echo(
        f"\nepisode: success={success} death={terminal=='lava'} timeout={terminal=='timeout'} "
        f"steps={step} return={ret:.3f} decision={elapsed/max(1, step)*1e3:.2f}ms"
    )

    if save:
        dst = Path(save)
        if dst.suffix.lower() == ".gif":
            save_gif(frames, str(dst))
            typer.echo(f"wrote GIF: {dst}")
        else:
            dst.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(frames):
                (dst / f"frame_{i:04d}.png").write_bytes(rgb_bytes(f))
            typer.echo(f"wrote {len(frames)} PNG frames -> {dst}")


if __name__ == "__main__":  # pragma: no cover
    app()