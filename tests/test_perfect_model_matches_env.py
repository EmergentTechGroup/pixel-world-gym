"""The PerfectModel must dream exactly what the environment will do.

The scientific claim of the whole project is "imagination == reality, if the
model is perfect". These tests pin the oracle model to the real simulator:
same position, same observation windows, same rewards/done flags, including
the poison tick count.
"""

import numpy as np
import pytest

from pixel_world_gym.actions import Action
from pixel_world_gym.agent.greedy import GreedyAgent
from pixel_world_gym.agent.tools import Session
from pixel_world_gym.grid import Terrain
from pixel_world_gym.scenarios import make_env
from pixel_world_gym.world_model.base import Trajectory
from pixel_world_gym.world_model.perfect import PerfectModel


@pytest.mark.parametrize("name", ["goal_seek", "key_door", "box_push", "poisoned_shortcut"])
def test_imagine_matches_real_forward_step(name):
    env = make_env(name, 0)
    env.reset()
    model = PerfectModel(env)
    model.sync(env.state)
    for i in range(25):
        state = model.reset_from_obs(env.observe(env.state))
        action = Action(i % 8)
        imagined_obs, imagined_reward, imagined_done = model.imagine(state, action)
        real_obs, real_reward, real_done, _info = env.step(action)
        assert np.array_equal(imagined_obs.window, real_obs.window)
        assert np.array_equal(imagined_obs.crop, real_obs.crop)
        assert imagined_obs.pos == real_obs.pos
        assert imagined_obs.inventory == real_obs.inventory
        assert imagined_reward == pytest.approx(float(real_reward))
        assert bool(imagined_done) == bool(real_done)
        if real_done:
            break


def test_imagine_core_equals_imagine_sans_obs():
    env = make_env("poisoned_shortcut", 3)
    env.reset()
    model = PerfectModel(env)
    model.sync(env.state)
    state = model.reset_from_obs(env.observe(env.state))
    for a in range(8):
        action = Action(a)
        core_next, core_r, core_d = model.imagine_core(state, action)
        full_next, full_r, full_d = model.imagine(state, action)
        assert core_r == pytest.approx(full_r)
        assert core_d == full_d
        assert isinstance(core_next, type(None)) is False
        assert core_next.inventory == full_next.inventory


def test_imagine_rollout_without_obs_matches_scores():
    env = make_env("goal_seek", 1)
    env.reset()
    model = PerfectModel(env)
    model.sync(env.state)
    state = model.reset_from_obs(env.observe(env.state))
    seq = [Action.E, Action.E, Action.S, Action.W, Action.E]
    with_obs = model.imagine_rollout(state, seq, gamma=0.95, with_obs=True)
    without_obs = model.imagine_rollout(state, seq, gamma=0.95, with_obs=False)
    assert isinstance(with_obs, Trajectory)
    assert with_obs.rewards == pytest.approx(without_obs.rewards)
    assert with_obs.dones == without_obs.dones
    assert with_obs.obs  # obs were materialized
    assert not without_obs.obs  # ...while the fast path skipped them
    assert without_obs.length == with_obs.length


def test_poison_countdown_matches_in_imagination():
    env = make_env("poisoned_shortcut", 0)
    env.reset()
    model = PerfectModel(env)
    sess = Session(env=env, model=model, gamma=0.95)
    sess.reset(0)
    greedy = GreedyAgent(sess, model)
    actions: list[Action] = []
    for _ in range(12):
        a = greedy.choose_action()
        actions.append(a)
        out = sess.act(a)
        if out["done"]:
            assert out["info"]["reason"] == "poison"  # greedy really dies poisoned
            break
    # re-anchor a pristine model on a fresh copy of the same seed
    env0 = make_env("poisoned_shortcut", 0)
    env0.reset()
    m2 = PerfectModel(env0)
    m2.sync(env0.state)
    start = m2.reset_from_obs(env0.observe(env0.state))
    imag = m2.imagine_rollout(start, actions, gamma=1.0, with_obs=False)
    assert imag.lava_touches >= 1
    assert imag.dones[-1] is True
    # poison shows up in imagined states exactly where the sim traced it
    cur = start
    for i, a in enumerate(actions):
        nxt, r, d = m2.imagine_core(cur, a)
        assert d == imag.dones[i]
        if nxt.poisoned > 0:
            assert int(nxt.terrain[nxt.agent]) == Terrain.LAVA  # poisoned while standing on lava
            break
        cur = nxt
    else:
        raise AssertionError("greedy's deed should involve poisoned lava in the dream")

def test_model_is_stateless_relative_to_real_env():
    env = make_env("box_push", 5)
    env.reset()
    model = PerfectModel(env)
    a = Session(env=env, model=model, gamma=0.95)
    a.reset(5)
    plan = a.imagine_seq([Action.E, Action.E, Action.W])
    assert env.state.step == 0  # imagining never advances the real sim
    a.act(Action.E)
    assert env.state.step == 1