"""AutoGluon: TabularPredictor for tables, MultiModalPredictor for text, images and mixed rows."""
from __future__ import annotations

import logging
import os
import shutil
import sys

import pandas as pd

from src.engines.external import catalog
from src.engines.external.base import TrainResult, TrainSpec

logger = logging.getLogger(__name__)

PRESETS = ("medium_quality", "good_quality", "high_quality", "best_quality")

# Packages a saved tabular model needs besides autogluon.tabular, by model family.
_MODEL_PACKAGES = {"LightGBM": "lightgbm", "XGBoost": "xgboost", "CatBoost": "catboost", "NeuralNetTorch": "torch"}

# Columns never reach a file name: a target called "a/b" must not create a folder.
def _folder(index: int) -> str:
    return f"target_{index}"


def _metric_for(spec: TrainSpec, target: pd.Series) -> str | None:
    if spec.is_classification:
        binary = target.nunique() == 2
        return {
            "accuracy": "accuracy", "f1": "f1_weighted", "precision": "precision_weighted",
            "recall": "recall_weighted", "roc_auc": "roc_auc" if binary else "roc_auc_ovr",
        }.get(spec.metric or "", "accuracy")
    return {"rmse": "root_mean_squared_error", "mae": "mean_absolute_error", "r2": "r2",
            "mape": "mean_absolute_percentage_error"}.get(spec.metric or "", "r2")


def _problem_type(spec: TrainSpec, target: pd.Series) -> str:
    if not spec.is_classification:
        return "regression"
    return "binary" if target.nunique() == 2 else "multiclass"


def _train_tabular(spec: TrainSpec, model_dir: str) -> TrainResult:
    from autogluon.tabular import TabularPredictor

    boards, best, packages = [], [], {"autogluon.tabular"}
    for index, target in enumerate(spec.targets):
        frame = spec.frame[spec.features + [target]]
        metric = _metric_for(spec, frame[target])
        training_dir = os.path.join(spec.work_dir, f"fit_{index}")
        logger.info("AutoGluon: training '%s' for %ss (%s, metric: %s)",
                    target, spec.budget_per_target, spec.preset, metric)
        fit_args = {"presets": spec.preset, "time_limit": spec.budget_per_target}
        if spec.folds > 1:
            fit_args["num_bag_folds"] = spec.folds
        if spec.n_jobs and spec.n_jobs > 0:
            fit_args["num_cpus"] = spec.n_jobs
        predictor = TabularPredictor(
            label=target, path=training_dir, eval_metric=metric, problem_type=_problem_type(spec, frame[target]),
            learner_kwargs={"random_state": spec.seed}, verbosity=2,
        ).fit(train_data=frame, **fit_args)

        board = predictor.leaderboard(silent=True)
        prefix = f"{target}: " if len(spec.targets) > 1 else ""
        boards.append(pd.DataFrame({
            "model": prefix + board["model"], "score": board["score_val"],
            "metric": metric, "fit_time": board["fit_time"],
        }))
        best.append(predictor.model_best)
        # Keeps the winning model and what it stacks on, not the dozens it was chosen from.
        clone = predictor.clone_for_deployment(os.path.join(model_dir, _folder(index)), return_clone=True)
        names = " ".join(clone.model_names())
        packages |= {package for family, package in _MODEL_PACKAGES.items() if family in names}
        shutil.rmtree(training_dir, ignore_errors=True)

    board = pd.concat(boards).sort_values("score", ascending=False, ignore_index=True)
    return TrainResult(
        best_model=" + ".join(dict.fromkeys(best)), leaderboard=board,
        serving={"kind": "tabular", "folders": {t: _folder(i) for i, t in enumerate(spec.targets)}},
        packages=sorted(packages),
        params={"presets": spec.preset},
    )


def _loader_workers() -> dict:
    """Data loader processes, stored in the model: predictions read a few rows, so none then.

    Windows and macOS start each one from scratch, importing AutoGluon again (about 15 seconds
    per process, at every validation), which costs far more than loading the batches here.
    """
    workers = {"env.num_workers_inference": 0}
    if sys.platform in ("win32", "darwin"):
        workers["env.num_workers"] = 0
    return workers


def _train_multimodal(spec: TrainSpec, model_dir: str) -> TrainResult:
    from autogluon.multimodal import MultiModalPredictor

    preset = "high_quality" if spec.preset in ("high_quality", "best_quality") else "medium_quality"
    column_types = {c: "text" for c in spec.text_columns}
    column_types.update({c: "image_path" for c in spec.image_columns})

    rows = []
    for index, target in enumerate(spec.targets):
        frame = spec.frame[spec.features + [target]]
        metric = _metric_for(spec, frame[target])
        logger.info("AutoGluon MultiModal: training '%s' for %ss (%s, metric: %s)",
                    target, spec.budget_per_target, preset, metric)
        predictor = MultiModalPredictor(
            label=target, problem_type=_problem_type(spec, frame[target]), eval_metric=metric,
            path=os.path.join(spec.work_dir, f"fit_{index}"), presets=preset, verbosity=2,
        ).fit(train_data=frame, time_limit=spec.budget_per_target, seed=spec.seed,
              column_types=column_types or None, hyperparameters=_loader_workers())
        # standalone: the backbone goes into the folder, so loading needs no download.
        predictor.save(os.path.join(model_dir, _folder(index)), standalone=True)
        score = predictor.fit_summary(verbosity=0).get(f"val_{metric}")
        rows.append({"model": f"{target}: MultiModalPredictor" if len(spec.targets) > 1 else "MultiModalPredictor",
                     "score": float(score) if score is not None else float("nan"), "metric": metric})
    return TrainResult(
        best_model="MultiModalPredictor", leaderboard=pd.DataFrame(rows),
        serving={"kind": "multimodal", "folders": {t: _folder(i) for i, t in enumerate(spec.targets)}},
        packages=["autogluon.multimodal"],
        params={"presets": preset},
    )


def train(spec: TrainSpec, model_dir: str) -> TrainResult:
    if spec.data_type == catalog.TABULAR:
        return _train_tabular(spec, model_dir)
    return _train_multimodal(spec, model_dir)
