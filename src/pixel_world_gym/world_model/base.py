"""World-model interface and trajectory types.

Both the oracle ``PerfectModel`` and the learned models operate in **obs
space**: the planner only ever sees ``Obs`` values, so swapping "perfect
simulator-as-model" for "learned approximation" is a one-line change in the
agent. Rewards/dones imagined by the model are indexed by the same stepping
convention as the real environment (imagined next obs lives one real decision
later).
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from pixel_world_gym.actions import Action
from pixel_world_gym.env import Obs


@dataclass(frozen=True)
class Trajectory:
    """The outcome of a sequence of imagined actions."""

    obs: list = field(default_factory=list)  # obs AFTER each action (len == len(actions))
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    actions: list = field(default_factory=list)
    lava_touches: int = 0  # steps onto poisoned lava along the imagined path

    @property
    def length(self) -> int:
        return len(self.actions)

    @property
    def death(self) -> bool:
        """A terminal step with a *negative* reward (lava). Reaching the goal or
        solving the box puzzle ends the episode with a positive reward, which is
        success, not death."""
        return any(d and r < 0 for d, r in zip(self.dones, self.rewards))

    def discounted_return(self, gamma: float, step_cost_fraction: float = 0.0) -> float:
        """Discounted sum of imagined rewards (gamma^t weighting)."""
        total = 0.0
        factor = 1.0
        for r in self.rewards:
            total += factor * (r - step_cost_fraction)
            factor *= gamma
        return total


class WorldModel(ABC):
    """Abstract interface every world model implements.

    The protocol is intentionally the one from the spec: reset from an
    observation into a model state, then consume actions one by one (or as a
    rollout) to get imagined observations/rewards/termination. The imagined
    trajectory must be *stateless with respect to the real environment*: the
    planner may call ``reset_from_obs`` as often as it pleases.
    """

    name: str = "worldmodel"

    @abstractmethod
    def reset_from_obs(self, obs: Obs):
        """Return a model state seeded from the given observation."""
        raise NotImplementedError

    @abstractmethod
    def imagine(self, state, action: Action) -> tuple[object, float, bool]:
        """One imagined transition (state', reward, done)."""
        raise NotImplementedError

    def imagine_core(self, state, action: Action) -> tuple[object, float, bool]:
        """Imagined transition that does *not* materialize an Obs.

        The returned next-state must still be acceptable as the ``state``
        argument of later ``imagine``/``imagine_core`` calls, so planners can
        chain long rollouts without paying for observation windows. Defaults to
        the full ``imagine`` (learned models plan in obs space, where the obs
        *is* the state).
        """
        return self.imagine(state, action)

    def imagine_rollout(self, state, actions: list[Action], *, gamma: float = 0.95, with_obs: bool = True) -> Trajectory:
        """Run a whole imagined action sequence from ``state``.

        With ``with_obs=False`` the per-step next states are still fully
        "imagination", just not wrapped in an Obs — meaningfully faster for the
        oracle model on long K-step plans.
        """
        traj = Trajectory()
        cur = state
        lava_touches = 0
        for a in actions:
            if with_obs:
                nxt, r, done = self.imagine(cur, a)
                traj.obs.append(nxt.obs if hasattr(nxt, "obs") else nxt)
            else:
                nxt, r, done = self.imagine_core(cur, a)
            traj.rewards.append(r)
            traj.dones.append(done)
            traj.actions.append(a)
            if self.is_poisoned(nxt):
                lava_touches += 1
            cur = nxt
            if done:
                break
        if lava_touches:
            traj = dataclasses.replace(traj, lava_touches=lava_touches)
        return traj

    def is_poisoned(self, state) -> bool:
        """Whether the model's current imagined state is poisoned lava. Learned
        models answer False (they plan in obs space); the oracle knows exactly."""
        return False

    def sync(self, real_state) -> None:
        """Optional hook: tell an oracle model exactly where the live env is.

        Called by the session before any real decision. Ignored by learned
        models (they never peek at true state).
        """
        return None