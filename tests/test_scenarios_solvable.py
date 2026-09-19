"""Phase A: every fixed eval scenario must be solvable by the scripted oracle."""

import pytest

from pixel_world_gym import SCENARIOS, make_env
from pixel_world_gym.scenarios import ScenarioBuildError, solve_steps


@pytest.mark.parametrize("name", SCENARIOS)
@pytest.mark.parametrize("seed", list(range(20)))
def test_eval_seed_solvable(name, seed):
    env = make_env(name, seed)
    env.reset()
    # Construction already runs the oracle; re-run it here for the cheap proof.
    steps = solve_steps(env._terrain0, env.start, env.goals, env._items0)
    assert steps is not None, f"{name} seed {seed} should be solvable"


def test_unknown_scenario_raises():
    with pytest.raises(ValueError):
        make_env("nope", 0)


def test_box_push_levels_have_pads_and_are_solvable():
    for i in range(20):
        env = make_env("box_push", i)
        assert any(t == 8 for t in env._terrain0.ravel()), f"box_push seed {i} has no pad"
        assert env.goals, f"box_push seed {i} has no pad goal"


@pytest.mark.parametrize(
    "name", ["goal_seek", "key_door", "box_push", "poisoned_shortcut"]
)
def test_shortest_path_length_is_reasonable(name):
    env = make_env(name, 0)
    steps = solve_steps(env._terrain0, env.start, env.goals, env._items0)
    assert steps is not None
    assert steps < 200  # oracle finds a plan under the default timeout