"""PerfectModel: the simulator itself as a world model.

This is the oracle upper bound. It uses the *same pure transition function*
as the live environment (``env.transition`` on the immutable ``State``), so
its imagined trajectory is byte-identical to what the real sim would do.

The pragmatic catch: the planner only hands the model ``Obs`` values
(egocentric windows), which do not carry the whole world. PerfectModel keeps a
small LRU cache from (agent, inventory, door_state) observations to the full
true ``State``, seeded by ``sync`` before every real decision. Once a state is
in the cache, multi-step imagined rollouts (including box pushes) stay exact.
"""

from __future__ import annotations

from collections import OrderedDict

from pixel_world_gym.actions import Action
from pixel_world_gym.env import Env, Obs, obs_from_state, transition
from pixel_world_gym.grid import State, Terrain
from pixel_world_gym.world_model.base import WorldModel


def _state_key(state: State) -> tuple:
    return (
        state.agent,
        tuple(sorted(state.inventory)),
        state.door_open,
    )


class PerfectModel(WorldModel):
    name = "perfect"

    def __init__(self, env: Env, cache_size: int = 8192) -> None:
        self._env = env.clone()
        self._cache: OrderedDict[tuple, State] = OrderedDict()
        self._cache_size = cache_size

    def sync(self, real_state: State) -> None:
        """Anchor the model to a real world state (called before each decision)."""
        self._cache.clear()
        self._put(real_state)

    def reset_from_obs(self, obs: Obs) -> Obs:
        return obs

    def is_poisoned(self, state) -> bool:
        """True when the imagined agent is standing on a poisoned lava tile
        (tracked for plan scoring; learned models answer False). Accepts either
        an ``Obs`` (planner handle, translated through the cache) or a State."""
        s = state if isinstance(state, State) else self._lookup(state)
        return s.poisoned > 0 and int(s.terrain[s.agent]) == Terrain.LAVA

    def _put(self, state: State) -> None:
        key = _state_key(state)
        self._cache[key] = state
        self._cache.move_to_end(key)
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def _lookup(self, s) -> State:
        if isinstance(s, State):
            return s
        key = (s.pos, tuple(sorted(s.inventory)), s.door_open)
        try:
            return self._cache[key]
        except KeyError as exc:  # pragma: no cover - planner always syncs first
            raise KeyError("PerfectModel has no state for this observation (forgot sync?)") from exc

    def imagine(self, state: Obs, action: Action) -> tuple[Obs, float, bool]:
        cur = self._lookup(state)
        nxt, reward, done, _info = transition(cur, action, self._env.dist)
        nxt_state = nxt.copy_with(step=cur.step + 1, last_reward=reward)
        self._put(nxt_state)
        obs = obs_from_state(nxt_state, self._env.dist)
        return obs, reward, done

    def imagine_core(self, state, action: Action) -> tuple[State, float, bool]:
        """Same transition as :meth:`imagine`, but returns the raw next State
        instead of an Obs. Planners that only score rewards skip the 11x11
        windows during long rollouts."""
        cur = self._lookup(state)
        nxt, reward, done, _info = transition(cur, action, self._env.dist)
        nxt_state = nxt.copy_with(step=cur.step + 1, last_reward=reward)
        self._put(nxt_state)
        return nxt_state, reward, done