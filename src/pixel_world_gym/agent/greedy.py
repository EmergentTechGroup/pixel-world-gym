"""Greedy one-step planner: maximize the *immediately imagined* reward.

This is the "no imagination" baseline. It enumerates every legal action,
dreams exactly one step ahead in the world model, and commits to the action
with the highest imagined reward. Any dead-ends, doors, boxes or delayed lava
deaths that only reveal themselves two or more steps out are invisible to it.
"""

from __future__ import annotations

from pixel_world_gym.actions import Action
from pixel_world_gym.agent.tools import Session
from pixel_world_gym.world_model.base import WorldModel


class GreedyAgent:
    name = "greedy"

    def __init__(self, session: Session, model: WorldModel) -> None:
        self.session = session
        self.model = model

    def choose_action(self) -> Action:
        obs = self.session.look()
        self.model.sync(self.session.env.state)
        state = self.model.reset_from_obs(obs)
        best_a, best_r = None, -1e18
        for a in self.session.legal_actions():
            _nxt, r, d = self.model.imagine(state, a)
            if d and r < 0:  # an imagined LAVA death is the worst plan
                r += -1e3  # reaching the goal (r > 0) is not a death
            if r > best_r:
                best_r, best_a = r, a
        if best_a is None:
            best_a = Action.WAIT
        return best_a