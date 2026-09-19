"""Configuration: a small dataclass loaded from YAML + CLI overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent.parent / "configs" / "default.yaml"


@dataclass
class Config:
    scenarios: list[str] = field(default_factory=lambda: ["goal_seek", "key_door", "box_push", "poisoned_shortcut"])
    eval_seeds: int = 20
    quick_seeds: int = 6
    k: int = 8
    n_shots: int = 48
    gamma: float = 0.95
    max_steps: int = 200
    result_dir: Path = field(default_factory=lambda: Path("results"))
    checkpoint_dir: Path = field(default_factory=lambda: Path("results/checkpoints"))
    dataset_dir: Path = field(default_factory=lambda: Path("results/datasets"))
    seed: int = 0
    learned_enabled: bool = True

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            raw: dict[str, Any] = yaml.safe_load(fh) or {}
        return cls(**{k: v for k, v in raw.items() if hasattr(cls, k)})

    def save_yaml(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "scenarios": self.scenarios,
            "eval_seeds": self.eval_seeds,
            "quick_seeds": self.quick_seeds,
            "k": self.k,
            "n_shots": self.n_shots,
            "gamma": self.gamma,
            "max_steps": self.max_steps,
            "seed": self.seed,
        }
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(payload, fh)

    def with_overrides(self, **kw: Any) -> "Config":
        return replace(self, **{k: v for k, v in kw.items() if v is not None})

    def for_dataset(self) -> Path:
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        return self.dataset_dir

    def checkpoint_for(self, scenario: str, model: str) -> Path:
        p = self.checkpoint_dir / f"{scenario}_{model}.pkl"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: str | os.PathLike | None = None) -> Config:
    p = Path(path) if path else DEFAULT_CONFIG
    return Config.from_yaml(p)