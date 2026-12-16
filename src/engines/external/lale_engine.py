"""Lale: Hyperopt over a small planned pipeline of scikit-learn operators."""
from __future__ import annotations

import logging
import os
import time

import joblib
import pandas as pd

from src.engines.external.base import TrainResult, TrainSpec

logger = logging.getLogger(__name__)

_CLASSIFICATION_METRICS = {
    "f1": "f1_weighted", "precision": "precision_weighted", "recall": "recall_weighted",
}
_REGRESSION_METRICS = {
    "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error",
}


def _encoder(frame: pd.DataFrame):
    """Numbers are imputed, everything else becomes ordinal codes: the operators below are
    plain scikit-learn estimators. Fitted on the training rows and saved with the model, so a
    prediction never depends on the batch it arrives in."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OrdinalEncoder

    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    other = [c for c in frame.columns if c not in numeric]
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        ), other),
    ])


def evaluations_for(time_budget: int | None) -> int:
    """Lale's own time limits are not usable: max_eval_time starts one process per trial, and
    max_opt_time answers a timeout with sys.exit(0). The budget bounds the number of evaluations
    instead of the wall clock, and the app says so next to the field."""
    return 10 if time_budget is None or time_budget >= 300 else 5


def _search(spec: TrainSpec, features, target: str):
    """One search: (best pipeline, label encoder or None, leaderboard rows)."""
    from lale.lib.lale import Hyperopt
    from lale.lib.sklearn import (
        PCA, LinearRegression, LogisticRegression, MinMaxScaler, RandomForestClassifier, RandomForestRegressor,
    )
    from sklearn.preprocessing import LabelEncoder

    labels, label_encoder = spec.frame[target], None
    if spec.is_classification:
        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(labels)
        planned = (MinMaxScaler | PCA) >> (LogisticRegression | RandomForestClassifier)
        scoring = _CLASSIFICATION_METRICS.get(spec.metric or "", "accuracy")
    else:
        labels = labels.to_numpy()
        planned = (MinMaxScaler | PCA) >> (LinearRegression | RandomForestRegressor)
        scoring = _REGRESSION_METRICS.get(spec.metric or "", "r2")

    evaluations = evaluations_for(spec.time_budget)
    logger.info("Lale: %d evaluations for '%s' (cross-validated %s)", evaluations, target, scoring)
    trained = Hyperopt(
        estimator=planned, max_evals=evaluations, cv=max(3, spec.folds), scoring=scoring,
        show_progressbar=False, verbose=False,
    ).fit(features, labels)
    best = trained.get_pipeline()
    if best is None:
        raise RuntimeError(f"Lale found no pipeline that trains '{target}' on this data.")

    board = trained.summary()
    board = board[board["status"] == "ok"] if "status" in board.columns else board
    prefix = f"{target}: " if len(spec.targets) > 1 else ""
    rows = []
    for name, entry in board.iterrows():
        operators = " >> ".join(step.name() for step in trained.get_pipeline(pipeline_name=name).steps_list())
        rows.append({"model": f"{prefix}{name}: {operators}", "score": -float(entry["loss"]), "metric": scoring})
    return best, label_encoder, rows


def train(spec: TrainSpec, model_dir: str) -> TrainResult:
    encoder = _encoder(spec.frame[spec.features])
    features = encoder.fit_transform(spec.frame[spec.features])
    started = time.time()
    files, rows, best = {}, [], []
    for index, target in enumerate(spec.targets):
        model, label_encoder, tried = _search(spec, features, target)
        files[target] = f"target_{index}.joblib"
        joblib.dump({"encoder": encoder, "model": model, "label_encoder": label_encoder},
                    os.path.join(model_dir, files[target]))
        rows += tried
        best.append(" >> ".join(step.name() for step in model.steps_list()))
    return TrainResult(
        best_model=" + ".join(dict.fromkeys(best)),
        leaderboard=pd.DataFrame(rows).sort_values("score", ascending=False, ignore_index=True),
        serving={"files": files},
        packages=["lale", "scikit-learn"],
        params={"evaluations": evaluations_for(spec.time_budget), "search_seconds": round(time.time() - started, 1)},
    )
