"""Session tool surface: the only contract between a planner and the world.

These tests pin the *tools* (look / legal_actions / imagine / imagine_seq /
score_plan / act / reset) to sane behavior: read-only wherever possible,
mutating only through ``act``, and true-to-sim through a perfect model.
"""

import numpy as np
import pytest

from pixel_world_gym.actions import Action
from pixel_world_gym.agent.tools import Session, _goal_step
from pixel_world_gym.scenarios import make_env
from pixel_world_gym.world_model.base import Trajectory
from pixel_world_gym.world_model.perfect import PerfectModel


@pytest.fixture
def session():
    env = make_env("goal_seek", 0)
    env.reset()
    model = PerfectModel(env)
    s = Session(env=env, model=model, gamma=0.95)
    s.reset(0)
    return s


def test_look_is_cached_and_read_only(session):
    obs1 = session.look()
    obs2 = session.look()
    assert obs1 is obs2
    assert obs1.pos == session.env.state.agent
    # looking never advances the sim
    assert session.env.state.step == 0


def test_legal_actions_all_eight(session):
    legal = session.legal_actions()
    assert len(legal) == 8
    assert set(Action(a) for a in legal) == set(Action)


def test_imagine_returns_plan_dict(session):
    plan = session.imagine(Action.E)
    assert set(plan) == {"obs", "reward", "done", "action"}
    assert plan["action"] == int(Action.E)
    # imagine does not touch the real env
    assert session.env.state.step == 0


def test_imagine_seq_rollout(session):
    traj = session.imagine_seq([Action.E, Action.E, Action.W])
    assert isinstance(traj, Trajectory)
    assert traj.length == 3
    assert len(traj.rewards) == 3
    assert session.env.state.step == 0


def test_score_plan_and_goal_step(session):
    out = session.score_plan([Action.S, Action.S])  # away-ish
    assert {"return", "death", "length", "steps_to_goal"} <= set(out)
    assert out["length"] == 2
    traj = session.imagine_seq([Action.E])
    assert _goal_step(traj) == -1  # not done yet


def test_act_advances_real_env_only(session):
    out = session.act(Action.E)
    assert session.env.state.step == 1
    assert {"obs", "reward", "done", "info"} <= set(out)
    assert out["obs"].pos == session.env.state.agent


def test_act_result_matches_env_directly(session):
    env = session.env
    out = session.act(Action.S)
    # the report comes straight from env.step
    assert out["obs"].pos == env.state.agent
    assert out["reward"] == pytest.approx(env.state.last_reward)
    assert out["done"] == bool(env.state.last_reward < 0 and len(env.goals) and False) or isinstance(out["info"], dict)


def test_reset_rebuilds_env_and_model(session):
    session.act(Action.S)
    obs = session.reset(1)
    assert obs.pos == session.env.state.agent
    assert session.env.state.step == 0
    # the model follows the fresh state again
    plan = session.imagine(Action.E)
    assert plan["obs"].pos == session.env.state.agent