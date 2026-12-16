"""H2O AutoML on a private, short-lived Java cluster. The winner is saved in H2O's
own binary format.

H2O also has a portable format (MOJO), but exporting one is reserved to its paid edition since
3.46.0.12. The binary format is part of the open-source edition; it needs a local cluster of
the same H2O version to predict, which serving_model.py starts."""
from __future__ import annotations

import logging
import os

import pandas as pd

from src.engines.external import catalog
from src.engines.external.base import TrainResult, TrainSpec
from src.engines.external.serving_model import free_port, h2o_frame_values, h2o_table

logger = logging.getLogger(__name__)

# Half of what H2O takes by default on an 8 GB machine; override for large datasets.
CLUSTER_MEMORY = os.environ.get("H2O_MAX_MEMORY", "2G")

# Families that `options["exclude_algos"]` may leave out. Ensembles combine the others.
BASE_ALGORITHMS = ["DRF", "GLM", "GBM", "XGBoost", "DeepLearning"]
ALGORITHMS = [*BASE_ALGORITHMS, "StackedEnsemble"]

_SORT_METRICS = {"rmse": "RMSE", "mae": "MAE"}


def _search_options(spec: TrainSpec) -> dict:
    excluded = list(spec.options.get("exclude_algos") or [])
    unknown = sorted(set(excluded) - set(ALGORITHMS))
    if unknown:
        raise ValueError(f"H2O AutoML has no algorithm called: {', '.join(unknown)}.")
    if set(BASE_ALGORITHMS) <= set(excluded):
        raise ValueError("Every H2O algorithm is excluded. Keep at least one besides StackedEnsemble.")
    options = {}
    if excluded:
        options["exclude_algos"] = excluded
    if spec.options.get("max_models"):
        options["max_models"] = int(spec.options["max_models"])
    if spec.options.get("balance_classes") and spec.is_classification:
        options["balance_classes"] = True
    return options


def _train_target(spec: TrainSpec, target: str, index: int, values: pd.DataFrame, search: dict, model_dir: str):
    """One search: (saved file, leaderboard, sort metric). The frames leave the cluster after it."""
    import h2o
    from h2o.automl import H2OAutoML

    labels = spec.frame[target].astype(str) if spec.is_classification else spec.frame[target]
    frame = h2o_table(values.assign(**{target: labels}), {target: "enum" if spec.is_classification else "real"})
    sort_metric = _SORT_METRICS.get(spec.metric or "", "AUTO")
    if spec.metric == "roc_auc" and spec.frame[target].nunique() == 2:
        sort_metric = "AUC"
    logger.info("H2O AutoML: training '%s' (%s, sort metric: %s)", target, spec.budget_text, sort_metric)
    automl = H2OAutoML(
        # 0 is H2O's "no limit", which it only accepts together with max_models.
        max_runtime_secs=spec.budget_per_target or 0, seed=spec.seed, sort_metric=sort_metric,
        nfolds=spec.folds if spec.folds > 1 else -1, verbosity=None, **search,
    )
    automl.train(x=spec.features, y=target, training_frame=frame)
    board = automl.leaderboard.as_data_frame() if automl.leaderboard is not None else pd.DataFrame()
    if board.empty:
        raise RuntimeError(f"H2O AutoML trained no model for '{target}' within the time budget. "
                           "Raise it and try again.")
    saved = h2o.save_model(automl.leader, path=model_dir, force=True, filename=f"h2o_model_{index}")
    h2o.remove(frame)
    return os.path.basename(saved), board, sort_metric


def train(spec: TrainSpec, model_dir: str) -> TrainResult:
    search = _search_options(spec)
    if spec.time_budget is None and not search.get("max_models"):
        raise ValueError("Without a time limit, H2O AutoML needs a maximum number of models.")
    if not catalog.java_available():
        raise RuntimeError("H2O AutoML needs a Java runtime, and java was not found on PATH or in JAVA_HOME.")
    import h2o

    # A free port makes h2o start its own cluster, so a job never joins (or shuts down) the
    # cluster of another job that runs at the same time.
    h2o.init(ip="127.0.0.1", port=free_port(), max_mem_size=CLUSTER_MEMORY, nthreads=spec.n_jobs,
             ice_root=spec.work_dir)
    try:
        h2o.no_progress()
        values = h2o_frame_values(spec.frame[spec.features])
        files, boards, best, sort_metrics = {}, [], [], []
        for index, target in enumerate(spec.targets):
            files[target], board, sort_metric = _train_target(spec, target, index, values, search, model_dir)
            metric = board.columns[1]
            higher_is_better = metric in ("auc", "aucpr", "r2")
            prefix = f"{target}: " if len(spec.targets) > 1 else ""
            boards.append(pd.DataFrame({
                "model": prefix + board["model_id"],
                "score": board[metric] if higher_is_better else -board[metric],
                "metric": metric if higher_is_better else f"-{metric}",
            }))
            best.append(str(board.iloc[0]["model_id"]))
            sort_metrics.append(sort_metric)
        leaderboard = pd.concat(boards, ignore_index=True)
        return TrainResult(
            best_model=" + ".join(dict.fromkeys(best)),
            leaderboard=leaderboard,
            serving={"files": files},
            packages=["h2o"],
            params={"sort_metric": ", ".join(dict.fromkeys(sort_metrics)), "models_trained": len(leaderboard)},
        )
    finally:
        try:
            h2o.cluster().shutdown(prompt=False)
        except Exception as error:
            logger.warning("Could not shut the H2O cluster down cleanly: %s", error)
