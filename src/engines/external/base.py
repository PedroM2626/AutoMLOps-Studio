"""What the runner hands an engine and what it gets back."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.engines.external import catalog


@dataclass
class TrainSpec:
    """One training request, already cleaned: targets have no gaps, features match the schema."""

    task: str
    data_type: str
    frame: pd.DataFrame
    features: list[str]
    targets: list[str]
    work_dir: str
    # Seconds for the whole search; None lets it run until the engine itself is done.
    time_budget: int | None = 120
    metric: str | None = None
    seed: int = 42
    folds: int = 0
    n_jobs: int = -1
    preset: str = "medium_quality"
    date_col: str | None = None
    horizon: int = 1
    group_col: str | None = None
    text_columns: list[str] = field(default_factory=list)
    image_columns: list[str] = field(default_factory=list)
    # Settings only one engine has; each engine module names the ones it reads.
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def is_classification(self) -> bool:
        return self.task in catalog.CLASSIFICATION_TASKS

    @property
    def budget_per_target(self) -> int | None:
        if self.time_budget is None:
            return None
        return max(10, int(self.time_budget / len(self.targets)))

    @property
    def budget_text(self) -> str:
        return "no time limit" if self.time_budget is None else f"{self.budget_per_target}s"


@dataclass
class TrainResult:
    """`leaderboard` has the columns model, score, metric and (optionally) fit_time, best first."""

    best_model: str
    leaderboard: pd.DataFrame
    # Merged into engine.json, which serving_model.py reads to load the model back.
    serving: dict[str, Any] = field(default_factory=dict)
    # Packages, besides mlflow/pandas/numpy, that a machine needs to load the model.
    packages: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
