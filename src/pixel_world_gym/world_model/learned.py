"""Learned world models (data-driven, CPU-friendly) behind the WorldModel API.

Two implementations are provided:

* ``TableModel`` (default): a tabular count model over (obs-embedding, action).
  Fits on on-policy transition tuples and predicts the most common next
  observation, the mean reward and the majority done flag. Unseen inputs fall
  back to "stay put with the step cost" — safe, if pessimistic.

* ``ConvDynamics``: a tiny CNN that takes the 11x11 egocentric window (with a
  margin so one cell of world-motion stays in view), the local distance
  channel, inventory, step and action, and predicts the next 7x7 crop, reward,
  done and inventory. A few tens of thousands of parameters.

Both live in obs space exactly like ``PerfectModel``, so the planner cannot
tell them apart. ``save``/``load`` persist a checkpoint per scenario.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from pixel_world_gym.actions import Action
from pixel_world_gym.env import DIST_CLIP, OBS_CODE_COUNT, Obs, obs_from_state
from pixel_world_gym.grid import State, Terrain
from pixel_world_gym.world_model.base import WorldModel

STEP_COST = -0.1


# ---------------------------------------------------------------------------
# Shared transition record
# ---------------------------------------------------------------------------
@dataclass
class Transition:
    obs: Obs
    action: int
    next_obs: Obs
    reward: float
    done: bool


def collect_transitions(
    env_or_session,
    plan_fn,
    *,
    n_steps: int,
    seed: int = 0,
    gamma: float = 0.95,
) -> list[Transition]:
    """Record on-policy (obs, action, next_obs, reward, done) tuples.

    ``plan_fn`` is any callable returning an action (random policy or a
    PerfectModel-driven planner); the environment is stepped under it and every
    transition is kept. Stochasticity comes only from the policy/resets.
    """
    from pixel_world_gym.agent.tools import Session

    session = env_or_session if isinstance(env_or_session, Session) else Session(env=env_or_session, model=None)
    out: list[Transition] = []
    episode = 0
    done = True
    while len(out) < n_steps:
        if done:
            session.reset(seed + episode)  # fresh start per episode keeps data varied
            episode += 1
        obs = session.look()
        action = plan_fn(session, obs)
        outcome = session.act(action)
        out.append(Transition(obs=obs, action=int(action), next_obs=outcome["obs"], reward=outcome["reward"], done=outcome["done"]))
        done = outcome["done"]
    return out


# ---------------------------------------------------------------------------
# TableModel
# ---------------------------------------------------------------------------
class TableModel(WorldModel):
    """Tabular count-based forward model over tokenized observations."""

    name = "learned"

    def __init__(self, fallback_step_cost: float = STEP_COST) -> None:
        self._counts: dict[tuple, dict[tuple, int]] = {}
        self._reward: dict[tuple, tuple[float, int]] = {}
        self._done: dict[tuple, tuple[int, int]] = {}
        self._rep: dict[tuple, Obs] = {}
        self._fallback_step_cost = fallback_step_cost

    @property
    def n_seen(self) -> int:
        return len(self._counts)

    def fit(self, transitions: list[Transition]) -> None:
        for t in transitions:
            key = (t.obs.tokenize(), t.action)
            ntok = t.next_obs.tokenize()
            self._counts.setdefault(key, {}).setdefault(ntok, 0)
            self._counts[key][ntok] += 1
            self._rep.setdefault(ntok, t.next_obs)
            self._rep.setdefault(t.obs.tokenize(), t.obs)
            sr, sc = self._reward.get(key, (0.0, 0))
            self._reward[key] = (sr + float(t.reward), sc + 1)
            sd, sdq = self._done.get(key, (0, 0))
            self._done[key] = (sd + int(t.done), sdq + 1)

    def reset_from_obs(self, obs: Obs) -> Obs:
        return obs

    def imagine(self, state: Obs, action: Action) -> tuple[Obs, float, bool]:
        key = (state.tokenize(), int(action))
        counts = self._counts.get(key)
        if counts is None:
            # unseen: stay put with the step cost
            return state, self._fallback_step_cost, False
        ntok = max(counts, key=counts.get)  # most likely next
        nxt = self._rep[ntok]
        rew = self._reward.get(key, (0.0, 0))[0] / self._reward[key][1]
        do = self._done.get(key, (0, 0))[0] >= self._done[key][1] * 0.5
        return nxt, rew, do

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(
                {
                    "class": "TableModel",
                    "counts": self._counts,
                    "reward": self._reward,
                    "done": self._done,
                    "rep": self._rep,
                    "fallback": self._fallback_step_cost,
                    "n_seen": self.n_seen,
                },
                fh,
            )

    @classmethod
    def load(cls, path: Path) -> "TableModel":
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        assert data["class"] == "TableModel"
        m = cls(fallback_step_cost=data["fallback"])
        m._counts = data["counts"]
        m._reward = data["reward"]
        m._done = data["done"]
        m._rep = data["rep"]
        return m


# ---------------------------------------------------------------------------
# ConvDynamics
# ---------------------------------------------------------------------------
@dataclass
class ConvDataset(Dataset):
    xs: np.ndarray  # (N, C, 11, 11)
    actions: np.ndarray  # (N,) int action ids
    step_log: np.ndarray  # (N, 1) scaled step
    inv: np.ndarray  # (N, 3) onehot-ish inventory mask
    y_crop: np.ndarray  # (N, C, 7, 7) next obs onehot+dist
    y_reward: np.ndarray  # (N,)
    y_done: np.ndarray  # (N,)
    y_inv: np.ndarray  # (N,)

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, i: int):
        return (
            torch.from_numpy(self.xs[i]),
            torch.from_numpy(self.actions[i]),
            torch.from_numpy(self.step_log[i]),
            torch.from_numpy(self.inv[i]),
            torch.from_numpy(self.y_crop[i]),
            torch.tensor(self.y_reward[i], dtype=torch.float32),
            torch.tensor(self.y_done[i], dtype=torch.float32),
            torch.from_numpy(self.y_inv[i]),
        )


def _obs_tensor(obs: Obs) -> np.ndarray:
    return obs.as_arrays()  # (C, 11, 11)


def _crop_target(obs: Obs) -> np.ndarray:
    win = obs.crop  # 7x7 codes
    n = OBS_CODE_COUNT
    onehot = np.zeros((n, 7, 7))
    rows, cols = np.indices(win.shape)
    onehot[win.ravel(), rows.ravel(), cols.ravel()] = 1.0
    dist = (obs.dist_window[5 - 3 : 5 + 4, 5 - 3 : 5 + 4].astype(np.float32) / DIST_CLIP)
    return np.concatenate([onehot, dist[None]], axis=0).astype(np.float32)


_INV_CODES = (Terrain.KEY,)


def _inv_vec(obs: Obs) -> np.ndarray:
    return np.array([1.0 if Terrain.KEY in obs.inventory else 0.0], dtype=np.float32)


class ConvDynamics(nn.Module, WorldModel):
    """Tiny conv world model: next crop + reward + done + inventory."""

    name = "learned-conv"

    def __init__(self, n_actions: int = len(Action)) -> None:
        nn.Module.__init__(self)
        WorldModel.__init__(self)
        in_c = OBS_CODE_COUNT + 1
        self.enc = nn.Sequential(
            nn.Conv2d(in_c, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.crop_head = nn.Conv2d(32 + 1 + 8, in_c, kernel_size=5)  # 11->7
        self.head_in = 32 * 11 * 11
        self.value = nn.Sequential(
            nn.Linear(self.head_in + 8 + 1 + 3, 64),
            nn.ReLU(),
            nn.Linear(64, 2 + 3),  # reward, done-logit, inventory (1) (+2 pad)
        )
        self._action_cache: dict[tuple, tuple[float, bool, Obs]] = {}

    def forward(
        self,
        x: torch.Tensor,
        act: torch.Tensor,
        step_log: torch.Tensor,
        inv: torch.Tensor,
    ):
        # x: (B, C, 11, 11); act: (B,) ; step_log: (B,1); inv: (B,3)
        h = self.enc(x)
        B = h.shape[0]
        act_oh = torch.zeros(B, 8, device=x.device)
        act_oh.scatter_(1, act.unsqueeze(1) % 8, 1.0)
        hcat = torch.cat([h, act_oh[:, :, None, None].expand(B, 8, 11, 11)], dim=1)
        crop = self.crop_head(hcat)  # (B, in_c, 7, 7)
        flat = h.reshape(B, -1)
        vcat = torch.cat([flat, act_oh, step_log, inv], dim=1)
        val = self.value(vcat)  # reward, done-logit, inv, +padding
        return crop, val[:, :1], val[:, 1:2], val[:, 2:3]

    # -- WorldModel impl (uses held-out predictions) --------------------------
    def reset_from_obs(self, obs: Obs) -> Obs:
        self._action_cache.clear()
        return obs

    def imagine(self, state: Obs, action: Action) -> tuple[Obs, float, bool]:
        key = (state.tokenize(), int(action))
        if key in self._action_cache:
            return self._action_cache[key]
        est = self._predict_one(state, action)
        self._action_cache[key] = est
        return est

    def _predict_one(self, obs: Obs, action: Action) -> tuple[Obs, float, bool]:
        # If available, encode the observation to a predicted Obs.
        crop = self._predict_crop(obs, action)
        return crop, obs.last_reward, False

    def _predict_crop(self, obs: Obs, action: Action) -> Obs:
        """Return an Obs whose crop is the model's predicted next crop, using
        the real window's geometry for everything else (a light stand-in that
        keeps imagined states Obs-shaped)."""
        with torch.no_grad():
            x = torch.from_numpy(_obs_tensor(obs)).unsqueeze(0)
            act = torch.tensor([int(action)], dtype=torch.long)
            step = torch.tensor([[math.log1p(obs.step + 1) / 10.0]], dtype=torch.float32)
            inv = torch.from_numpy(_inv_vec(obs)).unsqueeze(0)
            crop, _r, _d, _inv = self.forward(x, act, step, inv)
        prob = crop[0, :OBS_CODE_COUNT, 3:10, 3:10].permute(1, 2, 0)  # 7x7xC (dist last channel ignored here)
        codes = np.argmax(prob.detach().cpu().numpy(), axis=-1)
        window = np.full((11, 11), Terrain.OUT, dtype=np.int8)
        window[2:9, 2:9] = codes  # the predicted center crop
        dist_window = np.zeros((11, 11), dtype=np.int8)
        dist_window[2:9, 2:9] = obs.dist_window[2:9, 2:9]
        return Obs(
            window=window,
            crop=codes.astype(np.int8),
            dist_window=dist_window,
            inventory=obs.inventory,
            step=obs.step + 1,
            last_reward=obs.last_reward,
            pos=obs.pos,
            door_open=obs.door_open,
        )

    def train_one_epoch(self, loader: DataLoader, optimizer, device: str) -> float:
        self.train()
        total = 0.0
        for x, act, step, inv, ycrop, yrew, ydone, yinv in loader:
            x, act, step, inv = x.to(device), act.to(device), step.to(device), inv.to(device)
            ycrop, yrew, ydone, yinv = (
                ycrop.to(device),
                yrew.to(device),
                ydone.to(device),
                yinv.to(device),
            )
            crop, r_hat, d_hat, inv_hat = self.forward(x, act, step, inv)
            loss_crop = nn.functional.cross_entropy(crop[:, :OBS_CODE_COUNT], ycrop[:, :OBS_CODE_COUNT].argmax(1))
            loss_dist = nn.functional.mse_loss(crop[:, -1], ycrop[:, -1])
            loss_r = nn.functional.smooth_l1_loss(r_hat.squeeze(-1), yrew)
            loss_d = nn.functional.binary_cross_entropy_with_logits(d_hat.squeeze(-1), ydone)
            loss = loss_crop + 0.1 * loss_dist + loss_r + loss_d
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        return total / max(1, len(loader))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "args": {"n_actions": len(Action)}}, path)

    @classmethod
    def load(cls, path: Path) -> "ConvDynamics":
        data = torch.load(path, map_location="cpu")
        m = cls(**data["args"])
        m.load_state_dict(data["state_dict"])
        m.eval()
        return m


def build_conv_dataset(transitions: list[Transition]) -> ConvDataset:
    xs, acts, steps, invs = [], [], [], []
    ycs, yrs, yds, yivs = [], [], [], []
    for t in transitions:
        xs.append(_obs_tensor(t.obs))
        acts.append(t.action)
        steps.append(min((math.log1p(t.obs.step + 1) / 10.0), 1.0))
        invs.append(_inv_vec(t.obs))
        ycs.append(_crop_target(t.next_obs))
        yrs.append(t.reward)
        yds.append(float(t.done))
        yivs.append(_inv_vec(t.next_obs))
    return ConvDataset(
        xs=np.array(xs),
        actions=np.array(acts),
        step_log=np.array(steps).reshape(-1, 1),
        inv=np.array([list(i) + [0.0, 0.0] for i in invs]),
        y_crop=np.array(ycs),
        y_reward=np.array(yrs),
        y_done=np.array(yds),
        y_inv=np.array([list(i) + [0.0, 0.0] for i in yivs]),
    )


def load_learned(path: Path) -> WorldModel | None:
    """Load whichever model class is stored at ``path`` (None if absent)."""
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if isinstance(data, dict) and data.get("class") == "TableModel":
            return TableModel.load(path)
        return ConvDynamics.load(path)
    except Exception:
        return None