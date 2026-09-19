"""Pixel-gym CLI: eval, train, play, rollout, status.

Entry points:
    pixel-gym eval [--quick]
    pixel-gym train --scenario goal_seek --model table
    pixel-gym play --scenario key_door --seed 0
    pixel-gym rollout --scenario goal_seek --agent shooting --k 8
    pixel-gym status
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import typer

from pixel_world_gym.config import Config, load_config
from pixel_world_gym.eval import (
    run_evaluate,
    summarize,
    write_results,
)
from pixel_world_gym.scenarios import SCENARIOS
from pixel_world_gym import __version__

log = logging.getLogger("pixel_world_gym")

app = typer.Typer(help=f"Pixel World Gym ({__version__}) — imagine before you act.")


import click as _click  # noqa: E402


@app.command("eval")
def eval_cmd(
    quick: bool = typer.Option(False, "--quick", help="fewer seeds, must finish < 2 min on CPU"),
    k: int | None = typer.Option(None, "--k"),
    n_shots: int | None = typer.Option(None, "--n"),
    scenario: str | None = typer.Option(None, "--scenario", "-s", help="limit to one scenario"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Run the baseline benchmark and write results/SUMMARY.md."""
    cfg = load_config(config).with_overrides(k=k, n_shots=n_shots)
    if scenario:
        cfg.scenarios = [scenario]
    start = time.perf_counter()
    results = run_evaluate(cfg, quick=quick, progress=_progress)
    summary = summarize(results)
    write_results(cfg, results, summary, quick=quick)
    who = "quick" if quick else "full"
    typer.echo(f"{who} eval done in {time.perf_counter()-start:.2f}s")
    typer.echo(f"wrote results/latest.json and results/SUMMARY.md")


def _progress(done: int, total: int, scenario: str) -> None:
    typer.echo(f"  [{done}/{total}] {scenario}")


@app.command("train")
def train_cli(
    scenario: str = typer.Option("goal_seek", "--scenario", "-s"),
    model: str = typer.Option("table", "--model", "-m"),
    n_steps: int = typer.Option(4000, "--n-steps"),
    epochs: int = typer.Option(30, "--epochs"),
    seeds: int = typer.Option(1, "--seeds", help="sweep scenario seeds 0..seeds-1 for the dataset"),
    random_fraction: float = typer.Option(0.4, "--random-fraction"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Collect transitions and fit a learned world model (delegates to train_wm)."""
    from pixel_world_gym.train_wm import app as _wm_app

    _wm_app(["train", "--scenario", scenario, "--model", model, "--n-steps", str(n_steps), "--epochs", str(epochs), "--seeds", str(seeds), "--random-fraction", str(random_fraction)])


@app.command("play")
def play_cli(
    scenario: str = typer.Option("key_door", "--scenario", "-s"),
    seed: int = typer.Option(0, "--seed"),
    config: Path | None = typer.Option(None, "--config"),
) -> None:
    """Play a scenario as a human (wasd/p/o/u/q)."""
    from pixel_world_gym.play import play as run_play

    run_play(scenario=scenario, seed=seed, config=config)


@app.command("rollout")
def rollout_cli(
    scenario: str = typer.Option("goal_seek", "--scenario", "-s"),
    seed: int = typer.Option(0, "--seed"),
    agent: str = typer.Option("shooting", "--agent"),
    k: int = typer.Option(8, "--k"),
    n_shots: int = typer.Option(48, "--n"),
    save: str | None = typer.Option(None, "--save"),
    config: Path | None = typer.Option(None, "--config"),
    quiet: bool = typer.Option(False, "--quiet"),
) -> None:
    """Run one autonomous episode and, optionally, export a GIF."""
    from pixel_world_gym.rollout import rollout as run_rollout

    run_rollout(scenario=scenario, seed=seed, agent=agent, k=k, n_shots=n_shots, save=save, config=config, quiet=quiet)


@app.command("status")
def status_cmd(config: Path | None = typer.Option(None, "--config")) -> None:
    """Show whether the pieces of the pipeline are ready."""
    cfg = load_config(config)
    lines = [f"pixel-world-gym {__version__}", f"scenarios: {', '.join(SCENARIOS)}", ""]
    for sc in cfg.scenarios:
        ck = cfg.checkpoint_for(sc, "table")
        ds = cfg.for_dataset() / f"{sc}_table.pkl"
        lines.append(f"  {sc}: table-checkpoint={'yes' if ck.exists() else 'no'} dataset={'yes' if ds.exists() else 'no'}")
    typer.echo("\n".join(lines))


if __name__ == "__main__":
    app()