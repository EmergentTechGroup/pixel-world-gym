"""Depth-limited shooting planner.

Samples candidate action sequences of length ``k``, scores each one by a full
imagination rollout in the world model (discounted return, plus a large penalty
for any imagined death) and commits to the *first* action of the best sequence
— a receding horizon.

Candidates are a mix of:
  * random sequences under an action prior that favours moves but keeps the
    subgoal actions (PICK/USE) alive, and
  * greedy hill-climb sequences that step downhill along the model's own
    one-step reward gradient. Both are scored by the same K-step rollout, so
    imagination, not the prior, picks the winner.

Compared with greedy K=1, the horizon is what matters: the plans that open a
door (PICK ... USE) or avoid a distant lava trench only rank higher when the
rollout is deep enough to see the +5/-10 far beyond the immediate reward.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from pixel_world_gym.actions import Action
from pixel_world_gym.agent.tools import Session
from pixel_world_gym.world_model.base import WorldModel

DoorCode = 5  # Terrain.DOOR
KeyCode = 6  # Terrain.KEY

# action prior: moves dominate, but keep a real chance of WAIT/PICK/USE
_ACTION_PRIOR: dict[Action, float] = {
    Action.N: 0.18,
    Action.S: 0.18,
    Action.E: 0.18,
    Action.W: 0.18,
    Action.WAIT: 0.02,
    Action.PICK: 0.10,
    Action.DROP: 0.02,
    Action.USE: 0.14,
}
_DEATH_PENALTY = 100.0  # subtracted from the score of any plan with an imagined death
_LAVA_TOUCH_PENALTY = 20.0  # ...and from any plan that so much as steps on lava


class ShootingAgent:
    name = "shooting"

    def __init__(
        self,
        session: Session,
        model: WorldModel,
        k: int = 8,
        n_shots: int = 24,
        greedy_fraction: float = 0.4,
        gamma: float = 0.95,
        seed: int = 0,
    ) -> None:
        self.session = session
        self.model = model
        self.k = int(k)
        self.n_shots = int(n_shots)
        self.greedy_fraction = float(greedy_fraction)
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)
        self._prior = np.array([_ACTION_PRIOR[a] for a in Action], dtype=np.float64)
        self._prior /= self._prior.sum()
        self._counts: Counter[int] = Counter()

    def _sample_action(self) -> Action:
        return Action(int(self.rng.choice(list(range(len(Action))), p=self._prior)))

    def choose_action(self) -> Action:
        obs = self.session.look()
        self.model.sync(self.session.env.state)
        state = self.model.reset_from_obs(obs)
        legal = self.session.legal_actions()
        n_greedy = int(self.n_shots * self.greedy_fraction)
        shots: list[tuple[float, list[Action], object]] = []
        for i in range(self.n_shots):
            if i < n_greedy:
                seq = self._hill_climb_seq(state, legal, self.k)
            else:
                seq = [self._sample_action() for _ in range(self.k)]
                if seq[0] not in legal:
                    seq[0] = self.rng.choice(legal)
            shots.append((self._score(state, seq), seq, state))
        best = max(shots, key=lambda t: t[0])
        best_seq = best[1]
        if not best_seq:
            return Action.WAIT
        self._counts[int(best_seq[0])] += 1
        return best_seq[0]

    # -- candidate generation -------------------------------------------------
    def _hill_climb_seq(self, state, legal: list[Action], length: int) -> list[Action]:
        """A deterministic-looking K-step walk along the model's one-step gradient,
        with situational reflexes: standing on a key tries PICK, a closed door with
        a key in hand tries USE. Both are evaluated against the gradient, so the
        +5 door reward lets imagination win over the one-step move reward."""
        seq: list[Action] = []
        cur = state
        for _ in range(length):
            cands = [Action(int(self.rng.integers(0, len(Action)))) for _ in range(4)]
            if cands[0] not in legal:
                cands[0] = self.rng.choice(legal)
            if self._on_key(cur):
                cands.append(Action.PICK)
            if self._door_ready(cur):
                cands.append(Action.USE)
            best_a, best_r, best_nxt = cands[0], -1e18, None
            for a in cands:
                nxt, r, d = self.model.imagine(cur, a)
                r = float(r)
                if d and r < 0:  # imagined lava death: the plan must avoid it
                    r -= _DEATH_PENALTY
                if self.model.is_poisoned(nxt):  # touching lava at all is bad
                    r -= _LAVA_TOUCH_PENALTY
                if r > best_r:
                    best_r, best_a, best_nxt = r, a, nxt
            seq.append(best_a)
            if best_nxt is None:
                break
            cur = best_nxt
        return seq

    def _on_key(self, state) -> bool:
        """True when the agent is standing on a KEY tile (visible crops)."""
        return state.window[5, 5] == KeyCode  # central cell of the 11x11 window

    def _door_ready(self, state) -> bool:
        """A key in hand AND a closed door somewhere in the visible window."""
        return KeyCode in (state.inventory or ()) and np.any(state.window == DoorCode)

    # -- scoring ---------------------------------------------------------------
    def _score(self, state, seq: list[Action]) -> float:
        traj = self.model.imagine_rollout(state, seq, gamma=self.gamma, with_obs=False)
        score = traj.discounted_return(self.gamma)
        if traj.death:
            score -= _DEATH_PENALTY
        score -= _LAVA_TOUCH_PENALTY * traj.lava_touches
        return score

    def action_histogram(self, n: int = 400) -> dict[str, int]:
        for _ in range(n):
            self._counts[int(self._sample_action())] += 1
        return {Action(a).name: c for a, c in sorted(self._counts.items())}