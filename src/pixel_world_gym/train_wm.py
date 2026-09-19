"""Train a learned world model (Phase D).

Usage:
    python -m pixel_world_gym.train_wm --scenario goal_seek --model table --n-steps 4000

Collects on-policy transitions (a random + PerfectModel-shooting mix) on the
scenario's grid, fits ``table`` or ``conv``, and saves a checkpoint to
``results/checkpoints/<scenario>_<model>.pkl``. Reproducible per seed.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path

import numpy as np
import typer

from pixel_world_gym.actions import Action
from pixel_world_gym.agent.shooting import ShootingAgent
from pixel_world_gym.agent.tools import Session
from pixel_world_gym.config import Config, load_config
from pixel_world_gym.scenarios import make_env
from pixel_world_gym.world_model.learned import (
    ConvDynamics,
    TableModel,
    Transition,
    build_conv_dataset,
    collect_transitions,
)
from pixel_world_gym.world_model.perfect import PerfectModel

log = logging.getLogger("pixel_world_gym.train_wm")

app = typer.Typer(help="Collect data and train a learned world model.")


def random_plan(session, obs) -> Action:
    """Uniform random action plan (used to collect exploratory data)."""
    rng = np.random.default_rng((int(session.env.spec.seed) * 100301 + obs.step * 7919) & 0xFFFF)
    return Action(int(rng.integers(0, len(Action))))


def make_perfect_plan(cfg: Config, perfect: PerfectModel):
    """Build a shooting-perfect plan function bound to a specific oracle model."""

    def _plan(session, obs) -> Action:
        if session.model is not perfect:
            session.model = perfect
            session.model.sync(session.env.state)
        agent = ShootingAgent(session, perfect, k=cfg.k, n_shots=cfg.n_shots, gamma=cfg.gamma)
        return agent.choose_action()

    return _plan


def collect(
    cfg: Config,
    scenario: str,
    n_steps: int,
    out: Path,
    random_fraction: float,
    seeds: int = 1,
) -> Path:
    """Collect ``n_steps`` transitions under a random + shooting mix, saved to ``out``.

    Data is swept evenly across ``seeds`` distinct scenario seeds so the learned
    model sees several maze layouts instead of memorizing one. ``n_steps`` per
    seed is ``ceil(n_steps / seeds)``.
    """
    per_seed = int(np.ceil(n_steps / max(1, seeds)))
    n_random = int(per_seed * random_fraction)
    n_perfect = per_seed - n_random
    gathered: list[Transition] = []
    log.info(f"collecting per seed: {n_random} random + {n_perfect} shooting-perfect "
             f"(x{seeds} seeds -> ~{per_seed*seeds} transitions)")
    for seed in range(seeds):
        env = make_env(scenario, seed)
        perfect = PerfectModel(env)
        session = Session(env=env, model=perfect, gamma=cfg.gamma)
        if n_random > 0:
            gathered += collect_transitions(session, random_plan, n_steps=n_random, seed=seed)
        if n_perfect > 0:
            gathered += collect_transitions(session, make_perfect_plan(cfg, perfect), n_steps=n_perfect, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(gathered[:n_steps], fh)
    log.info(f"saved {len(gathered[:n_steps])} transitions -> {out}")
    return out


def _train(table_or_conv: str, transitions: list[Transition], out: Path, epochs: int) -> WorldModel:
    from pixel_world_gym.world_model.base import WorldModel

    t0 = time.perf_counter()
    if table_or_conv == "table":
        wm = TableModel()
        wm.fit(transitions)
        wm.save(out)
        log.info(f"table fit: {wm.n_seen} (obs, action) entries in {time.perf_counter()-t0:.2f}s")
    elif table_or_conv == "conv":
        import torch
        from torch.utils.data import DataLoader

        wm = ConvDynamics()
        loader = DataLoader(build_conv_dataset(transitions), batch_size=64, shuffle=True)
        optim = torch.optim.Adam(wm.parameters(), lr=3e-3)
        for ep in range(1, epochs + 1):
            loss = wm.train_one_epoch(loader, optim, "cpu")
            if ep % 5 == 0 or ep == epochs or loss < 0.1:
                log.info(f"epoch {ep}/{epochs}: loss={loss:.4f}")
        wm.save(out)
        log.info(f"conv trained in {time.perf_counter()-t0:.2f}s")
    else:
        raise ValueError(table_or_conv)
    log.info(f"checkpoint -> {out}")
    return wm


@app.command("train")
def train_cmd(
    scenario: str = typer.Option("goal_seek", "--scenario", "-s"),
    model: str = typer.Option("table", "--model", "-m", help="table | conv"),
    n_steps: int = typer.Option(4000, "--n-steps"),
    epochs: int = typer.Option(30, "--epochs"),
    random_fraction: float = typer.Option(0.4, "--random-fraction"),
    seeds: int = typer.Option(1, "--seeds", help="sweep scenario seeds 0..seeds-1 for the dataset"),
    data: Path | None = typer.Option(None, "--data", help="existing dataset pkl (else collected on the fly)"),
    config: Path | None = typer.Option(None, "--config"),
    out: Path | None = typer.Option(None, "--out", help="checkpoint pkl path"),
) -> None:
    """Collect transitions and fit a learned world model."""
    cfg = load_config(config)
    out = out or cfg.checkpoint_for(scenario, model)
    if data is None:
        data = cfg.for_dataset() / f"{scenario}_{model}.pkl"
        collect(cfg, scenario, n_steps, data, random_fraction, seeds=seeds)
    with open(data, "rb") as fh:
        transitions: list[Transition] = pickle.load(fh)
    log.info(f"loaded {len(transitions)} transitions from {data}")
    wm = _train(model, transitions, out, epochs)
    typer.echo(f"checkpoint written: {out}  ({type(wm).__name__}, {getattr(wm, 'n_seen', '-')})")


@app.command("collect")
def collect_cmd(
    scenario: str = typer.Option("goal_seek", "--scenario", "-s"),
    n_steps: int = typer.Option(4000, "--n-steps"),
    random_fraction: float = typer.Option(0.4, "--random-fraction"),
    seeds: int = typer.Option(1, "--seeds", help="sweep scenario seeds 0..seeds-1"),
    config: Path | None = typer.Option(None, "--config"),
    out: Path | None = typer.Option(None, "--out"),
) -> None:
    """Only collect a transition dataset (no training)."""
    cfg = load_config(config)
    out = out or cfg.for_dataset() / f"{scenario}_data.pkl"
    collect(cfg, scenario, n_steps, out, random_fraction, seeds=seeds)
    typer.echo(f"dataset written: {out}")


if __name__ == "__main__":  # pragma: no cover
    app()