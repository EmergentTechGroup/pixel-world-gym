"""Random baseline agent (uniform over legal actions)."""

from __future__ import annotations

import numpy as np

from pixel_world_gym.actions import Action
from pixel_world_gym.agent.tools import Session


class RandomAgent:
    name = "random"

    def __init__(self, session: Session, seed: int = 0) -> None:
        self.session = session
        self.rng = np.random.default_rng(seed)

    def choose_action(self) -> Action:
        legal = self.session.legal_actions()
        return self.rng.choice(legal)