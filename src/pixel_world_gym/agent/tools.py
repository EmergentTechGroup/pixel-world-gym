"""Tool-using agent surface.

A ``Session`` closes over the environment and the current world model and
exposes the tools the planner (or a human / future LLM adapter) may call.
Only ``act`` changes the true environment; everything else is read-only or
runs inside the model's imagination. Tool results are plain dicts, so they can
also be handed to a text adapter behind a ``--llm`` flag later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pixel_world_gym.actions import Action
from pixel_world_gym.env import Env, Obs
from pixel_world_gym.grid import State
from pixel_world_gym.world_model.base import Trajectory, WorldModel


@dataclass
class Session:
    """Binds a live environment + a world model into one tool surface."""

    env: Env
    model: WorldModel
    gamma: float = 0.95
    _obs: Obs | None = field(default=None, init=False, repr=False)

    # -- tool: look -----------------------------------------------------------
    def look(self) -> Obs:
        if self._obs is None:
            self._obs = self.env.observe(self.env.state)
        return self._obs

    # -- tool: legal_actions --------------------------------------------------
    def legal_actions(self) -> list[Action]:
        return list(self.env.legal_actions())

    # -- tool: imagine (one-step dream) ----------------------------------------
    def imagine(self, action: Action) -> dict:
        obs = self.look()
        self.model.sync(self.env.state)
        state = self.model.reset_from_obs(obs)
        nxt, reward, done = self.model.imagine(state, action)
        return {
            "obs": nxt,
            "reward": float(reward),
            "done": bool(done),
            "action": int(action),
        }

    # -- tool: imagine_seq (multi-step dream) -----------------------------------
    def imagine_seq(self, seq: list[Action]) -> Trajectory:
        obs = self.look()
        self.model.sync(self.env.state)
        state = self.model.reset_from_obs(obs)
        traj = self.model.imagine_rollout(state, seq, gamma=self.gamma)
        return traj

    # -- tool: score_plan -------------------------------------------------------
    def score_plan(self, seq: list[Action]) -> dict:
        traj = self.imagine_seq(seq)
        return {
            "return": traj.discounted_return(self.gamma),
            "death": traj.death,
            "length": traj.length,
            "steps_to_goal": _goal_step(traj),
        }

    # -- tool: act (the ONLY thing that changes the real world) -----------------
    def act(self, action: Action) -> dict:
        self.model.sync(self.env.state)
        obs = self.look()
        if hasattr(self.model, "predict") and self.model.name.startswith("learned"):
            pass  # learned models plan from obs only
        obs_next, reward, done, info = self.env.step(action)
        self._obs = obs_next
        return {"obs": obs_next, "reward": float(reward), "done": bool(done), "info": info}

    # -- tool: reset -------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Obs:
        obs = self.env.reset(seed)
        self._obs = obs
        self.model.sync(self.env.state)
        return obs


def _goal_step(traj: Trajectory) -> int:
    for i, done in enumerate(traj.dones):
        return i + 1 if done else -1
    return -1


def random_action(rng: np.random.Generator, legal: list[Action]) -> Action:
    return rng.choice(legal)