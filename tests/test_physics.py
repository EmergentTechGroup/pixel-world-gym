"""Phase A: deterministic grid physics unit tests."""

import numpy as np
import pytest

from pixel_world_gym.actions import Action
from pixel_world_gym.env import (
    POISON_TICKS,
    REWARD_DEATH,
    REWARD_DOOR,
    REWARD_GOAL,
    STEP_COST,
    Env,
    EnvSpec,
    transition,
    obs_from_state,
)
from pixel_world_gym.grid import State, Terrain, distance_map


def _tiny_env(terrain: np.ndarray, start=(1, 1), goals=None, items=None) -> Env:
    goals = goals or [(1, 3)]
    spec = EnvSpec(name="test", width=terrain.shape[1], height=terrain.shape[0], max_steps=50)
    env = Env(spec)
    env.build(terrain, start, list(goals), items)
    return env


def _empty_grid(h=3, w=5) -> np.ndarray:
    g = np.full((h, w), Terrain.EMPTY, dtype=np.int8)
    g[0, :], g[-1, :], g[:, 0], g[:, -1] = Terrain.EMPTY, Terrain.EMPTY, Terrain.EMPTY, Terrain.EMPTY
    return g


def test_move_updates_agent_pos():
    grid = _empty_grid(h=4, w=5)
    grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1] = Terrain.WALL, Terrain.WALL, Terrain.WALL, Terrain.WALL
    env = _tiny_env(grid, goals=[(1, 3)])
    env.reset()
    obs, reward, done, info = env.step(Action.S)
    assert env.state.agent == (2, 1)
    assert not done
    # walked one tile *away* from goal (dist 2 -> 3), so shaped reward is negative
    assert reward == pytest.approx(STEP_COST + 0.5 * (2.0 - 3.0))


def test_wall_blocks_movement():
    grid = _empty_grid()
    grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1] = Terrain.WALL, Terrain.WALL, Terrain.WALL, Terrain.WALL
    grid[1, 2] = Terrain.WALL
    env = _tiny_env(grid, goals=[(1, 4)])
    env.reset()
    _obs, reward, done, _info = env.step(Action.E)  # blocked by wall
    assert env.state.agent == (1, 1)
    assert not done
    assert reward == pytest.approx(STEP_COST)


def test_lava_poisons_then_kills():
    grid = _empty_grid()
    grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1] = Terrain.WALL, Terrain.WALL, Terrain.WALL, Terrain.WALL
    grid[1, 2] = Terrain.LAVA
    env = _tiny_env(grid)
    env.reset()
    # stepping onto lava sets a poison countdown, it does NOT terminate instantly
    obs, reward, done, info = env.step(Action.E)  # onto lava at (1,2)
    assert not done
    assert env.state.poisoned == POISON_TICKS
    # each transition ticks poison down; death fires when the count hits zero
    for _ in range(POISON_TICKS - 1):
        obs, _r, done, _i = env.step(Action.WAIT)
        assert not done
    obs, reward, done, info = env.step(Action.WAIT)
    assert done
    assert info["reason"] == "poison"
    # death dominates any positive shaping toward the goal
    assert reward <= REWARD_DEATH + 5

def test_poison_ticks_down_even_off_lava_and_never_refreshes_while_stood_on_lava():
    grid = _empty_grid()
    grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1] = Terrain.WALL, Terrain.WALL, Terrain.WALL, Terrain.WALL
    grid[1, 2] = Terrain.LAVA
    env = _tiny_env(grid)
    env.reset()
    env.step(Action.E)  # poisoned by lava, standing on it (4)
    # standing in the lava does not renew the timer
    for _ in range(POISON_TICKS - 1):
        env.step(Action.WAIT)
    # walking off to dry land does not cure: the timer keeps running to its end
    _o, _r, done, info = env.step(Action.W)
    assert done and info["reason"] == "poison"
    assert env.state.poisoned == 0


def test_goal_terminates_with_positive_reward():
    grid = _empty_grid()
    grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1] = Terrain.WALL, Terrain.WALL, Terrain.WALL, Terrain.WALL
    grid[1, 2] = Terrain.GOAL
    env = _tiny_env(grid)
    env.reset()
    obs, reward, done, info = env.step(Action.E)
    assert done
    assert info["reason"] == "goal"
    assert reward >= REWARD_GOAL


def test_pick_key_use_door():
    grid = _empty_grid(h=4, w=5)
    grid[0, :] = Terrain.WALL
    grid[3, :] = Terrain.WALL
    grid[:, 0] = Terrain.WALL
    grid[:, 4] = Terrain.WALL
    grid[1, 3] = Terrain.DOOR  # door wall
    grid[2, 3] = Terrain.GOAL
    env = _tiny_env(grid, start=(1, 1), goals=[(2, 3)])
    env.build(
        env._terrain0,
        (1, 1),
        [(2, 3)],
        {Terrain.KEY: ((1, 2),)},
    )
    env.reset()
    # blocked by closed door
    env.step(Action.E)  # (1,2) key tile (can stand on it)
    _o, r, done, _ = env.step(Action.PICK)
    assert Terrain.KEY in env.state.inventory
    # door still closed: cannot pass
    _o, _r, _d, _info = env.step(Action.E)
    _o, _r, _d, _info = env.step(Action.W)
    _o, r, done, info = env.step(Action.USE)
    assert env.state.door_open
    assert r >= REWARD_DOOR - 1  # door reward + step cost
    # now can pass
    _o, _r, done, info = env.step(Action.E)  # (1,2)
    _o, _r, done, info = env.step(Action.E)  # through the open door to (1,3)
    assert not done
    _o, _r, done, info = env.step(Action.S)  # (2,3) is the goal tile
    assert done and info["reason"] == "goal"


def test_drop_key_puts_it_back():
    grid = _empty_grid()
    env = _tiny_env(grid)
    env.build(env._terrain0, (1, 1), [(1, 4)], {Terrain.KEY: ((1, 2),)})
    env.reset()
    env.step(Action.E)
    env.step(Action.PICK)
    assert Terrain.KEY in env.state.inventory
    _o, _r, _d, _ = env.step(Action.DROP)
    assert Terrain.KEY not in env.state.inventory
    assert (1, 2) in env.state.items[Terrain.KEY]


def test_box_push_on_move():
    grid = np.full((3, 5), Terrain.EMPTY, dtype=np.int8)
    grid[0, :] = Terrain.WALL
    grid[2, :] = Terrain.WALL
    grid[:, 0] = Terrain.WALL
    grid[:, 4] = Terrain.WALL
    env = _tiny_env(grid, start=(1, 1), goals=[(1, 4)])
    env.build(env._terrain0, (1, 1), [(1, 4)], {Terrain.BOX: ((1, 2),)})
    env.reset()
    _o, _r, _d, info = env.step(Action.E)  # push box (1,2)->(1,3)
    assert env.state.items[Terrain.BOX] == ((1, 3),)
    assert env.state.agent == (1, 2)
    assert info.get("pushed")
    # box now leans against the right border wall: further push is blocked
    _o, _r2, _d, _info = env.step(Action.E)
    assert env.state.items[Terrain.BOX] == ((1, 3),)
    assert env.state.agent == (1, 2)


def test_box_blocked_against_border_wall():
    grid = np.full((4, 6), Terrain.EMPTY, dtype=np.int8)
    grid[0, :] = Terrain.WALL
    grid[3, :] = Terrain.WALL
    grid[:, 0] = Terrain.WALL
    grid[:, 5] = Terrain.WALL
    env = _tiny_env(grid, start=(1, 1), goals=[(2, 4)])
    env.build(env._terrain0, (1, 1), [(2, 4)], {Terrain.BOX: ((1, 4),)})
    env.reset()
    env.step(Action.E)  # (1,2)
    env.step(Action.E)  # (1,3)
    pos0 = env.state.agent
    _o, _r, _d, info = env.step(Action.E)  # box against right border cannot move
    assert env.state.items[Terrain.BOX] == ((1, 4),)
    assert env.state.agent == pos0


def test_wait_pick_on_empty_do_nothing():
    grid = _empty_grid()
    env = _tiny_env(grid)
    env.reset()
    pos0 = env.state.agent
    _o, r, _d, _ = env.step(Action.WAIT)
    assert env.state.agent == pos0
    _o, r, _d, _ = env.step(Action.PICK)
    assert env.state.inventory == ()


def test_step_advances_counter_and_timeout():
    grid = _empty_grid()
    env = _tiny_env(grid)
    e2 = _tiny_env(grid)
    e2.spec.max_steps = 3
    env.build(env._terrain0, (1, 1), [(1, 4)])
    e2.build(e2._terrain0, (1, 1), [(1, 4)])
    e2.reset()
    for _ in range(3):
        _o, _r, done, info = e2.step(Action.WAIT)
    assert done and info["reason"] == "timeout"


def test_water_is_passable():
    grid = _empty_grid()
    grid[1, 2] = Terrain.WATER
    env = _tiny_env(grid)
    env.reset()
    env.step(Action.E)
    assert env.state.agent == (1, 2)


def test_transition_is_pure():
    grid = _empty_grid()
    env = _tiny_env(grid)
    env.reset()
    dist = env.dist
    s0 = env.state
    s1, r1, d1, _ = transition(s0, Action.E, dist)
    s2, r2, d2, _ = transition(s0, Action.E, dist)
    assert r1 == r2 and d1 == d2
    assert s1.agent == s2.agent
    assert s1.inventory == s2.inventory
    assert s1.door_open == s2.door_open
    assert np.array_equal(s1.terrain, s2.terrain)
    assert s1.items == s2.items
    # helper: two Envs over the same world step identically
    e2 = _tiny_env(grid)
    e2.build(grid, (1, 1), [(1, 4)])
    e2.reset()
    a, x, y, _ = env.step(Action.E)
    b, p, q, _ = e2.step(Action.E)
    assert np.array_equal(a.window, b.window)


def test_observation_window_shape_and_sentinel():
    grid = _empty_grid(h=4, w=5)
    env = _tiny_env(grid, start=(1, 1))
    env.build(grid, (1, 1), [(1, 4)])
    env.reset()
    obs = env.observe(env.state)
    assert obs.window.shape == (11, 11)
    assert obs.crop.shape == (7, 7)
    assert obs.pos == (1, 1)


def test_distance_map_treats_lava_and_door_as_walkable():
    grid = _empty_grid(h=4, w=5)
    grid[1, 2] = Terrain.LAVA
    dist = distance_map(grid, [(1, 4)])
    # lava tile gets a finite naive distance (danger ignored)
    assert int(dist[1, 2]) < np.iinfo(np.uint16).max


def test_output_order_deterministic_across_env_same_seed():
    a = make_env_same(0)
    b = make_env_same(0)
    a.reset()
    b.reset()
    for _ in range(10):
        o1, _, d1, _ = a.step(Action.E)
        o2, _, d2, _ = b.step(Action.E)
    assert np.array_equal(o1.window, o2.window)
    assert d1 == d2


def make_env_same(seed):
    from pixel_world_gym import make_env

    return make_env("goal_seek", seed)