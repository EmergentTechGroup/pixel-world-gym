"""Smoke tests for the eval harness (the machine that writes SUMMARY.md).

Fast path only: a single scenario x single seed so the suite stays quick, but
exercises the whole pipeline run_evaluate -> summarize -> write_results.
"""

import json
import math

import pytest

from pixel_world_gym.config import Config
from pixel_world_gym.eval import (
    EpisodeRecord,
    run_evaluate,
    run_episode,
    summarize,
    write_results,
)
from pixel_world_gym.scenarios import make_env
from pixel_world_gym.agent.greedy import GreedyAgent
from pixel_world_gym.agent.random import RandomAgent
from pixel_world_gym.agent.tools import Session
from pixel_world_gym.world_model.perfect import PerfectModel


@pytest.fixture
def tiny_cfg(tmp_path):
    cfg = Config()
    cfg.scenarios = ["goal_seek"]
    cfg.quick_seeds = 1
    cfg.eval_seeds = 1
    cfg.result_dir = tmp_path / "results"
    cfg.learned_enabled = False
    return cfg


def test_run_episode_records_terminal_state():
    env = make_env("goal_seek", 0)
    env.reset()
    model = PerfectModel(env)
    sess = Session(env=env, model=model, gamma=0.95)
    sess.reset(0)
    rec = run_episode(
        sess,
        GreedyAgent(sess, model),
        gamma=0.95,
        track_disagreement=False,
    )
    assert isinstance(rec, EpisodeRecord)
    assert 0 < rec.steps <= env.spec.max_steps
    assert rec.scenario == "goal_seek"
    # a 5x-ish maze greedy run terminates in a real terminal reason
    assert rec.success or rec.death or rec.timeout


@pytest.mark.parametrize("agent", ["random", "greedy", "shooting"])
def test_run_episode_each_baseline_finishes(tiny_cfg, agent):
    env = make_env("goal_seek", 0)
    env.reset()
    model = PerfectModel(env)
    sess = Session(env=env, model=model, gamma=0.95)
    sess.reset(0)
    if agent == "random":
        a = RandomAgent(sess, seed=0)
    elif agent == "greedy":
        a = GreedyAgent(sess, model)
    else:
        from pixel_world_gym.agent.shooting import ShootingAgent

        a = ShootingAgent(sess, model, k=tiny_cfg.k, n_shots=tiny_cfg.n_shots, gamma=0.95, seed=0)
    rec = run_episode(sess, a, gamma=0.95, track_disagreement=False)
    assert rec.ret != float("nan")
    assert rec.decision_ms >= 0


def test_run_evaluate_produces_all_baseline_rows(tiny_cfg):
    res = run_evaluate(tiny_cfg, quick=True)
    # random, greedy:perfect, shooting:perfect (+ learned placeholder)
    roster = {"random", "greedy:perfect", "shooting:perfect", "learning" if False else "shooting:learned"}
    got = set()
    for recs in res["goal_seek"].values():
        got.update(r.agent for r in recs)
    assert roster <= got


def test_summarize_aggregates(tiny_cfg):
    from pixel_world_gym.agent.shooting import ShootingAgent

    env = make_env("goal_seek", 0)
    env.reset()
    model = PerfectModel(env)
    sess = Session(env=env, model=model, gamma=0.95)
    sess.reset(0)
    recs = [
        run_episode(sess, RandomAgent(sess, seed=0), gamma=0.95, track_disagreement=False),
        run_episode(sess, GreedyAgent(sess, model), gamma=0.95, track_disagreement=False),
    ]
    rows = summarize({"goal_seek": {"random": [recs[0]], "greedy:perfect": [recs[1]]}})
    by_agent = {r["agent"]: r for r in rows}
    assert by_agent["random"]["n"] == 1
    assert by_agent["random"]["success_rate"] in (0.0, 1.0)
    assert by_agent["greedy:perfect"]["n"] == 1


def test_write_results_persists_json_and_markdown(tiny_cfg):
    env = make_env("goal_seek", 0)
    env.reset()
    model = PerfectModel(env)
    sess = Session(env=env, model=model, gamma=0.95)
    sess.reset(0)
    recs = {"goal_seek": {"random": [run_episode(sess, RandomAgent(sess, seed=0), gamma=0.95, track_disagreement=False)]}}
    summary = summarize(recs)
    payload = write_results(tiny_cfg, recs, summary, quick=True)
    json_path = tiny_cfg.result_dir / "latest.json"
    md_path = tiny_cfg.result_dir / "SUMMARY.md"
    assert json_path.exists()
    assert md_path.exists()
    blob = json.loads(json_path.read_text())
    assert blob["quick"] is True
    assert blob["episodes"] and blob["summary"]
    md = md_path.read_text()
    assert "goal_seek" in md
    assert "Imagination helped?" in md
    assert payload["summary"] == summary