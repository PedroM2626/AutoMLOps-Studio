"""FLAML: budget-driven search for tabular tasks, plus its native forecasting and ranking."""
from __future__ import annotations

import logging
import os
import pickle

import pandas as pd

from src.engines.external import catalog
from src.engines.external.base import TrainResult, TrainSpec

logger = logging.getLogger(__name__)

# Studio metric -> FLAML metric. Anything else is left to FLAML ("auto").
_METRICS = {
    "accuracy": "accuracy", "r2": "r2", "rmse": "rmse", "mae": "mae", "mape": "mape",
}


_BOOSTING = ["lgbm", "xgboost", "catboost"]
_TREES = [*_BOOSTING, "xgb_limitdepth", "rf", "extra_tree"]


def estimators_for(task: str) -> list[str]:
    """Learners offered for `options["estimators"]`; an empty choice leaves them to FLAML."""
    if task == "ranking":
        return ["lgbm", "xgboost"]  # the others reject the query groups
    if task == "forecast":
        return list(_TREES)
    linear = ["lrl1", "lrl2"] if task in catalog.CLASSIFICATION_TASKS else []
    return [*_TREES, *linear, "kneighbor"]


def _metric_for(spec: TrainSpec, target: pd.Series) -> str:
    binary = target.nunique() == 2
    if spec.metric == "roc_auc":
        return "roc_auc" if binary else "roc_auc_ovr"
    if spec.metric == "f1":
        return "macro_f1"
    if spec.task == "ranking":
        return "auto"
    return _METRICS.get(spec.metric or "", "auto")


def _forecast_frame(spec: TrainSpec) -> tuple[pd.DataFrame, dict]:
    """Order the frame for FLAML's native time series task and return its extra fit settings.

    FLAML asserts that a forecast task has an integer `period` and reads the timestamps from
    the first column, named in `time_col`; without both it raises before the search starts.
    """
    if not spec.date_col or spec.date_col not in spec.frame.columns:
        raise ValueError("FLAML forecasting needs the date column.")
    frame = spec.frame.copy()
    frame[spec.date_col] = pd.to_datetime(frame[spec.date_col])
    frame = frame.dropna(subset=[spec.date_col]).sort_values(spec.date_col, kind="mergesort")
    if frame[spec.date_col].duplicated().any():
        raise ValueError(
            f"FLAML forecasting needs one row per timestamp; '{spec.date_col}' has repeated values."
        )
    columns = [spec.date_col] + [c for c in spec.features if c != spec.date_col]
    frame = frame[columns + spec.targets].reset_index(drop=True)
    return frame, {"time_col": spec.date_col, "period": max(1, int(spec.horizon))}


def _ranking_frame(spec: TrainSpec) -> tuple[pd.DataFrame, dict]:
    """Prepare the frame for FLAML's learning-to-rank task.

    The ranker reads queries as consecutive row blocks and wants integer relevance grades, so
    rows are sorted by the query column and the target is cast; an unsorted frame or a float
    target fails inside LightGBM instead of producing a model.
    """
    if not spec.group_col or spec.group_col not in spec.frame.columns:
        raise ValueError("FLAML ranking needs the query/group column.")
    if spec.frame[spec.group_col].isna().any():
        raise ValueError("The query/group column must have a value in every training row.")
    target = spec.targets[0]
    grades = pd.to_numeric(spec.frame[target], errors="coerce")
    if grades.isna().any() or not (grades == grades.round()).all():
        raise ValueError("FLAML ranking needs integer relevance grades in the target column.")
    frame = spec.frame.assign(**{target: grades.astype("int64")})
    frame = frame.sort_values(spec.group_col, kind="mergesort").reset_index(drop=True)
    return frame, {"groups": frame.groupby(spec.group_col, sort=False).size().tolist()}


def train(spec: TrainSpec, model_dir: str) -> TrainResult:
    from flaml import AutoML

    frame, extra, features = spec.frame, {}, spec.features
    task = "classification" if spec.is_classification else "regression"
    if spec.task == "forecast":
        (frame, extra), task = _forecast_frame(spec), "ts_forecast"
        features = [spec.date_col] + [c for c in spec.features if c != spec.date_col]
    elif spec.task == "ranking":
        (frame, extra), task = _ranking_frame(spec), "rank"

    chosen = list(spec.options.get("estimators") or [])
    unknown = sorted(set(chosen) - set(estimators_for(spec.task)))
    if unknown:
        raise ValueError(f"FLAML does not train {spec.task} with: {', '.join(unknown)}.")
    if chosen:
        extra["estimator_list"] = chosen
    if spec.options.get("max_iter"):
        extra["max_iter"] = int(spec.options["max_iter"])
    elif spec.time_budget is None:
        # FLAML would fit each learner once; its early_stop waits for a convergence that
        # did not come within minutes on 120 rows.
        raise ValueError("Without a time limit, FLAML needs a maximum number of trials.")

    rows, files, configs = [], {}, {}
    for index, target in enumerate(spec.targets):
        metric = _metric_for(spec, frame[target])
        settings = {
            "task": task,
            "metric": metric,
            "time_budget": -1 if spec.time_budget is None else spec.budget_per_target,
            "seed": spec.seed,
            "n_jobs": spec.n_jobs,
            "log_file_name": os.path.join(spec.work_dir, f"flaml_{index}.log"),
            "verbose": 3,
            # The runner owns the MLflow run; FLAML would add a child run per trial to it.
            "mlflow_logging": False,
            **extra,
        }
        if spec.folds > 1 and task in ("classification", "regression"):
            settings.update(eval_method="cv", n_splits=spec.folds)
        automl = AutoML()
        logger.info("FLAML: searching '%s' (%s, metric: %s)", target, spec.budget_text, metric)
        automl.fit(X_train=frame[features], y_train=frame[target], **settings)
        if not automl.best_estimator:
            raise RuntimeError(f"FLAML found no model for '{target}'. Raise the time budget.")

        files[target] = f"target_{index}.pkl"
        with open(os.path.join(model_dir, files[target]), "wb") as handle:
            pickle.dump(automl, handle)

        configs[target] = {"estimator": automl.best_estimator, "config": automl.best_config}
        prefix = f"{target}: " if len(spec.targets) > 1 else ""
        for learner, loss in (automl.best_loss_per_estimator or {}).items():
            if loss is None or loss == float("inf"):
                continue
            # FLAML minimises: scores are reported as 1 - loss for metrics where higher is better.
            higher_is_better = metric in ("accuracy", "macro_f1", "roc_auc", "roc_auc_ovr", "r2")
            rows.append({"model": f"{prefix}{learner}", "score": float(1 - loss if higher_is_better else -loss),
                         "metric": metric if higher_is_better or metric == "auto" else f"-{metric}"})

    board = pd.DataFrame(rows).sort_values("score", ascending=False, ignore_index=True)
    best = " + ".join(dict.fromkeys(config["estimator"] for config in configs.values()))
    return TrainResult(
        best_model=best,
        leaderboard=board,
        serving={"files": files},
        packages=["flaml", "scikit-learn", "lightgbm", "xgboost", "catboost"],
        params={"best_config": configs},
    )
