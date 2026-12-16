"""Run one external engine as a Studio job: train, score the holdout, log a servable model.

Called inside the job's own process by `src.tracking.manager`. Every engine goes through the
same steps, so the runs can be compared and any of them can be registered and served.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import io
import json
import logging
import os
import shutil
import tempfile
import time

import numpy as np
import pandas as pd

from src.engines.external import catalog, images, serving_model
from src.engines.external.base import TrainResult, TrainSpec
from src.engines.metrics import LOWER_IS_BETTER, holdout_metrics, holdout_signature

logger = logging.getLogger(__name__)

_MODULES = {
    "autogluon": "src.engines.external.autogluon_engine",
    "flaml": "src.engines.external.flaml_engine",
    "h2o": "src.engines.external.h2o_engine",
    "lale": "src.engines.external.lale_engine",
}
# Loggers these libraries cut off from the root logger, which is the one the job log reads.
_ENGINE_LOGGERS = ("autogluon", "flaml", "flaml.automl", "flaml.automl.logger", "h2o", "lale")

DEFAULT_METRIC = {
    "classification": "accuracy", "image_classification": "accuracy", "multi_task": "accuracy",
    "multi_label": "f1_micro", "image_multi_label": "f1_micro",
    "regression": "r2", "multi_regression": "r2", "forecast": "r2", "ranking": "ndcg",
}


def build_schema(frame: pd.DataFrame) -> list[dict]:
    """Name and type of each feature. Short category lists are kept too, for the What-If form."""
    schema = []
    for name in frame.columns:
        column = {"name": str(name), "kind": serving_model.column_kind(frame[name])}
        if column["kind"] == "string":
            values = frame[name].dropna().astype(str).unique()
            if len(values) <= 30 and len(values) < len(frame) / 2 and max(map(len, values)) <= 80:
                column["values"] = sorted(values)
        schema.append(column)
    return schema


def _image_frames(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """The vision tab hands over a folder; the split happens here, once, with a fixed seed."""
    from sklearn.model_selection import train_test_split

    if config["task"] == "image_multi_label":
        frame, targets = images.frame_from_label_table(config["image_dir"], config["label_csv"])
        stratify = None
    else:
        frame, targets = images.frame_from_class_folders(config["image_dir"]), [images.LABEL_COLUMN]
        stratify = frame[images.LABEL_COLUMN] if frame[images.LABEL_COLUMN].value_counts().min() > 1 else None
    test_size = float(config.get("test_size", 0.2))
    if stratify is not None and round(len(frame) * test_size) < stratify.nunique():
        stratify = None
    train, test = train_test_split(frame, test_size=test_size, random_state=42, stratify=stratify)
    return train.reset_index(drop=True), test.reset_index(drop=True), targets


def _clean_targets(frame: pd.DataFrame, targets: list[str], classification: bool) -> pd.DataFrame:
    absent = [target for target in targets if target not in frame.columns]
    if absent:
        raise ValueError(f"Target column not found: {', '.join(absent)}")
    frame = frame.dropna(subset=targets).reset_index(drop=True)
    for target in targets:
        values = frame[target]
        if not classification:
            frame[target] = pd.to_numeric(values)
        elif pd.api.types.is_float_dtype(values) and (values == values.round()).all():
            # A gap in the CSV turned 0/1 labels into 0.0/1.0; the gap is gone by now.
            frame[target] = values.astype("int64")
        elif not (pd.api.types.is_integer_dtype(values) or pd.api.types.is_bool_dtype(values)):
            frame[target] = values.astype(str)
        elif pd.api.types.is_bool_dtype(values):
            frame[target] = values.astype("int64")
    return frame


def _time_budget(config: dict) -> int | None:
    """Seconds; 0 in the job asks for no limit, and a job that says nothing gets two minutes."""
    budget = config.get("time_budget")
    return 120 if budget is None else int(budget) or None


def prepare(config: dict, work_dir: str) -> tuple[TrainSpec, pd.DataFrame | None, list[dict]]:
    """Turn a job configuration into a training request, the holdout rows and the input schema."""
    engine, task = config["engine"], config["task"]
    data_type = catalog.normalise_data_type(task, config.get("data_type"))
    if not catalog.supports(engine, task, data_type):
        raise ValueError(f"{catalog.label(engine)} does not train {task} on {data_type} data.")

    if data_type == catalog.IMAGE:
        train, test, targets = _image_frames(config)
        image_columns, text_columns = [images.IMAGE_COLUMN], []
    else:
        train, test = config["train_df"].copy(), config.get("test_df")
        test = None if test is None or len(test) == 0 else test.copy()
        target = config["target"]
        targets = [str(t) for t in target] if isinstance(target, (list, tuple)) else [str(target)]
        image_columns = list(config.get("image_columns") or []) if data_type == catalog.MULTIMODAL else []
        text_columns = list(config.get("selected_nlp_cols") or []) if data_type in (catalog.TEXT, catalog.MULTIMODAL) else []
        if image_columns and config.get("image_dir"):
            for frame in filter(lambda f: f is not None, (train, test)):
                for column in image_columns:
                    frame[column] = images.resolve_paths(frame[column], config["image_dir"])
    if data_type == catalog.TEXT and not text_columns:
        raise ValueError("Choose the text column in step 1 (Data) to train on text.")
    if data_type == catalog.MULTIMODAL and not (text_columns or image_columns):
        raise ValueError("Choose at least one text or image column to train on mixed data.")

    train.columns = [str(c) for c in train.columns]
    classification = task in catalog.CLASSIFICATION_TASKS
    train = _clean_targets(train, targets, classification)
    if test is not None:
        test.columns = [str(c) for c in test.columns]
        if all(target in test.columns for target in targets):
            test = _clean_targets(test, targets, classification)
        test = test if len(test) and all(target in test.columns for target in targets) else None
    if len(train) < 10:
        raise ValueError(f"Only {len(train)} training rows have a target value; at least 10 are needed.")
    for target in targets:
        if classification and train[target].nunique() < 2:
            raise ValueError(f"The target '{target}' has a single class in the training rows.")

    date_col = config.get("date_col") if task == "forecast" else None
    features = [c for c in train.columns if c not in targets]
    if date_col:
        train[date_col] = pd.to_datetime(train[date_col])
        features = [date_col] + [c for c in features if c != date_col]
    # An empty column teaches nothing, and the engines disagree on what to do with one.
    features = [c for c in features if train[c].notna().any()]
    if not features:
        raise ValueError("No feature column is left to train on.")
    schema = build_schema(train[features])
    frame = serving_model.apply_schema(train, schema)
    frame[targets] = train[targets]

    folds = int((config.get("validation_params") or {}).get("folds") or 0)
    spec = TrainSpec(
        task=task, data_type=data_type, frame=frame, features=features, targets=targets, work_dir=work_dir,
        time_budget=_time_budget(config), metric=config.get("optimization_metric"),
        seed=config["random_state"] if isinstance(config.get("random_state"), int) else 42,
        folds=folds if config.get("validation_strategy") in ("cv", "stratified_cv") else 0,
        n_jobs=int(config.get("n_jobs") or -1), preset=config.get("engine_preset") or "medium_quality",
        date_col=date_col, horizon=int(config.get("forecast_horizon") or 1), group_col=config.get("group_col"),
        text_columns=text_columns, image_columns=image_columns, options=dict(config.get("engine_options") or {}),
    )
    return spec, test, schema


def _holdout_id(config: dict, spec: TrainSpec, test: pd.DataFrame | None) -> str | None:
    """Same formula as the Studio engine, on the rows as the wizard split them."""
    if spec.data_type != catalog.IMAGE:
        return holdout_signature(config.get("test_df"), config.get("target"))
    # Paths change with every job's working folder; the place inside the archive does not.
    names = test[images.IMAGE_COLUMN].map(lambda path: os.path.relpath(path, config["image_dir"]))
    return holdout_signature(test.assign(**{images.IMAGE_COLUMN: names}),
                             [str(config.get("image_archive")), *spec.targets])


def _plain(value):
    return value.item() if hasattr(value, "item") else value


def _write_manifest(config, spec, result, schema, model_dir) -> dict:
    manifest = {
        "engine": config["engine"], "task": spec.task, "data_type": spec.data_type, "targets": spec.targets,
        "features": schema, "image_columns": spec.image_columns, "text_columns": spec.text_columns,
        **result.serving,
    }
    if spec.is_classification:
        manifest["classes"] = {t: [_plain(v) for v in sorted(spec.frame[t].unique())] for t in spec.targets}
    with open(os.path.join(model_dir, serving_model.MANIFEST), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return manifest


def score_holdout(model: serving_model.EngineModel, spec: TrainSpec, test: pd.DataFrame):
    """(metrics, truth, predictions) on rows no engine has seen."""
    if spec.date_col:
        test = test.sort_values(spec.date_col, kind="mergesort").reset_index(drop=True)
    predictions = model.predict(None, test)
    truth = test[spec.targets]
    if len(spec.targets) > 1:
        return holdout_metrics(spec.task, truth.to_numpy(), predictions.to_numpy()), truth, predictions
    target = spec.targets[0]
    probabilities = labels = None
    if spec.is_classification:
        labels = model.classes[target]
        if set(truth[target].unique()) <= set(labels):
            probabilities = model.predict(None, test, {"probabilities": True}).to_numpy()
    metrics = holdout_metrics(spec.task, truth[target].to_numpy(), predictions, probabilities, labels)
    return metrics, truth, predictions


def _plots(spec: TrainSpec, truth: pd.DataFrame, predictions) -> dict:
    """The holdout chart of the Results tab, as PNG bytes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(spec.targets) > 1:
        return {}
    actual = truth[spec.targets[0]].to_numpy()
    figure, axis = plt.subplots(figsize=(6, 4.5))
    if spec.is_classification:
        from sklearn.metrics import ConfusionMatrixDisplay
        if len(np.unique(actual)) > 25:
            plt.close(figure)
            return {}
        ConfusionMatrixDisplay.from_predictions(actual, predictions, ax=axis, cmap="Blues", colorbar=False,
                                                xticks_rotation=45)
        name = "Confusion Matrix (holdout)"
    elif spec.task == "forecast":
        axis.plot(actual, label="Actual")
        axis.plot(predictions, label="Forecast")
        axis.set_xlabel("Holdout step")
        axis.legend()
        name = "Forecast (holdout)"
    else:
        axis.scatter(actual, predictions, s=12, alpha=0.6)
        low, high = min(np.min(actual), np.min(predictions)), max(np.max(actual), np.max(predictions))
        axis.plot([low, high], [low, high], linestyle="--", color="gray")
        axis.set_xlabel("Actual")
        axis.set_ylabel("Predicted")
        name = "Predicted vs Actual (holdout)"
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight", dpi=90)
    plt.close(figure)
    return {name: ("mpl", buffer.getvalue())}


def _requirements(packages: list[str]) -> list[str]:
    pins = []
    for package in ["mlflow", "pandas", "numpy", *packages]:
        try:
            pins.append(f"{package}=={importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            logger.info("%s is not installed, so the model does not require it.", package)
    return pins


def _signature(schema, targets):
    """Whole numbers and dates are declared as double and text, the types JSON can carry;
    the model converts them back to what it was trained on."""
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, ParamSchema, ParamSpec, Schema

    kinds = {"integer": "double", "number": "double", "boolean": "boolean", "datetime": "string", "string": "string"}
    inputs = Schema([ColSpec(kinds[column["kind"]], column["name"]) for column in schema])
    return ModelSignature(inputs=inputs, params=ParamSchema([ParamSpec("probabilities", "boolean", False)]))


def signature_frame(frame: pd.DataFrame, schema: list[dict]) -> pd.DataFrame:
    """Rows in the types the logged signature declares, ready for `pyfunc` predict."""
    result = serving_model.apply_schema(frame, schema)
    for column in schema:
        if column["kind"] == "integer":
            result[column["name"]] = result[column["name"]].astype("float64")
        elif column["kind"] == "datetime":
            result[column["name"]] = result[column["name"]].astype(str)
    return result


def _log_model(result: TrainResult, model_dir: str, schema, spec: TrainSpec, engine: str):
    import mlflow

    return mlflow.pyfunc.log_model(
        name="model",
        python_model=serving_model.__file__,
        artifacts={"engine_model": model_dir},
        signature=_signature(schema, spec.targets),
        pip_requirements=_requirements(result.packages),
        metadata={"external_engine": engine, "task": spec.task},
    )


def consumption_code(run_id: str, spec: TrainSpec, schema: list[dict], tracking_uri: str) -> str:
    first = signature_frame(spec.frame[spec.features].head(1), schema).iloc[0]
    row = {name: (None if pd.isna(value) else _plain(value)) for name, value in first.items()}
    if spec.image_columns:
        row.update({column: "path/to/image.jpg" for column in spec.image_columns})
    lines = ",\n    ".join(f"{json.dumps(name)}: [{value!r}]" for name, value in row.items())
    code = (
        "import mlflow\nimport pandas as pd\n\n"
        f"mlflow.set_tracking_uri({tracking_uri!r})\n"
        f'model = mlflow.pyfunc.load_model("runs:/{run_id}/model")\n\n'
        f"rows = pd.DataFrame({{\n    {lines},\n}})\n"
        "print(model.predict(rows))\n"
    )
    if spec.is_classification:
        code += 'print(model.predict(rows, params={"probabilities": True}))\n'
    return code


def run_external_job(config: dict, log, status_queue) -> None:
    """Train `config['engine']` and report through the same messages the Studio engine uses."""
    import mlflow

    engine, label = config["engine"], catalog.label(config["engine"])
    reason = catalog.unavailable_reason(engine, config["task"], config.get("data_type"))
    if reason:
        raise RuntimeError(f"{label} cannot run here: {reason}.")
    for name in _ENGINE_LOGGERS:
        logging.getLogger(name).propagate = True

    # One line per file probed on the Hugging Face Hub would bury the engine's own log.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    experiment = "".join(c for c in config.get("experiment_name", "") if ord(c) < 128) or "External_Engines"
    base_dir = config.get("work_dir") or tempfile.mkdtemp(prefix="automlops_engine_")
    work_dir, model_dir = os.path.join(base_dir, "work"), os.path.join(base_dir, "model")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    started = time.time()
    try:
        log(f"[JOB] Preparing data for {label}")
        if config.get("image_archive"):
            config = {**config, "image_dir": images.extract_archive(config["image_archive"],
                                                                     os.path.join(base_dir, "images"))}
        spec, test, schema = prepare(config, work_dir)
        holdout_id = _holdout_id(config, spec, test)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=f"{engine}_{spec.task}") as run:
            run_id = run.info.run_id
            # Sent early so a cancelled job can close this run instead of leaving it "running".
            status_queue.put({"type": "run", "mlflow_run_id": run_id})
            mlflow.set_tags({
                "engine": engine, "task_type": spec.task, "external_engine": "true",
                "is_cv": str(spec.data_type == catalog.IMAGE).lower(), "logged_model_artifact_path": "model",
                **({"holdout_id": holdout_id} if holdout_id else {}),
            })
            mlflow.log_params({
                "engine": engine, "task_type": spec.task, "data_type": spec.data_type,
                "target": ", ".join(spec.targets)[:500], "time_budget_s": spec.time_budget or "no limit", "seed": spec.seed,
                "requested_metric": spec.metric, "train_rows": len(spec.frame), "features": len(spec.features),
                **{f"option_{name}": str(value)[:500] for name, value in spec.options.items()},
            })

            log(f"[JOB] {label} is training on {len(spec.frame)} rows and {len(spec.features)} features "
                f"({spec.budget_text}{' per target' if len(spec.targets) > 1 and spec.time_budget else ''})")
            result = importlib.import_module(_MODULES[engine]).train(spec, model_dir)
            log(f"[JOB] {label} finished training. Best model: {result.best_model}")

            _write_manifest(config, spec, result, schema, model_dir)
            mlflow.log_params({key: str(value)[:500] for key, value in result.params.items()})
            mlflow.log_param("best_model", result.best_model[:500])
            mlflow.log_text(result.leaderboard.to_csv(index=False, lineterminator="\n"), "leaderboard.csv")
            _log_model(result, model_dir, schema, spec, engine)

            # Scored through the saved files, so a holdout score is also proof that the model
            # that was logged loads and predicts.
            metrics, plots = {}, {}
            if test is not None:
                log(f"[JOB] Scoring {len(test)} holdout rows")
                model = serving_model.EngineModel.from_folder(model_dir)
                try:
                    metrics, truth, predictions = score_holdout(model, spec, test)
                finally:
                    model.close()
                mlflow.log_metrics({f"holdout_{name}": value for name, value in metrics.items()
                                    if isinstance(value, (int, float)) and np.isfinite(value)})
                try:
                    plots = _plots(spec, truth, predictions)
                    for name, (_, png) in plots.items():
                        from PIL import Image
                        mlflow.log_image(Image.open(io.BytesIO(png)), f"plots/{name.split(' (')[0].replace(' ', '_')}.png")
                except Exception as error:
                    log(f"[JOB] Holdout chart skipped: {error}")

            metric = spec.metric if spec.metric in metrics else DEFAULT_METRIC[spec.task]
            validation_score = float(result.leaderboard["score"].max())
            if metric in metrics:
                score, source = float(metrics[metric]), "holdout"
                score = -score if metric in LOWER_IS_BETTER else score
            else:
                score, source, metric = validation_score, "engine validation", str(result.leaderboard["metric"].iloc[0])
            if np.isfinite(validation_score):
                mlflow.log_metric("engine_validation_score", validation_score)

            code = consumption_code(run_id, spec, schema, mlflow.get_tracking_uri())
            mlflow.log_text(code, "consumption_sample.py")
            try:
                from src.core.notebook_generator import generate_external_notebook
                notebook = os.path.join(work_dir, f"{engine}_pipeline.ipynb")
                generate_external_notebook(config, spec, result.best_model, notebook)
                mlflow.log_artifact(notebook)
            except Exception as error:
                log(f"[JOB] Notebook generation failed: {error}")

        duration = time.time() - started
        summaries = {
            str(row["model"]): {"score": float(row["score"]), "trial_name": str(row["metric"]),
                                "duration": float(row.get("fit_time", 0.0) or 0.0)}
            for _, row in result.leaderboard.head(20).iterrows() if np.isfinite(row["score"])
        }
        status_queue.put({"type": "report", "model_name": f"{label}: {result.best_model}", "report": {
            "score": score, "metrics": metrics, "run_id": run_id, "plots": plots, "consumption_code": code,
            "best_trial_number": "n/a",
        }})
        log(f"[JOB] Training complete! Best: {result.best_model} Score: {score:.4f} ({metric}, {source}), "
            f"{duration:.0f}s")
        status_queue.put({
            "type": "done", "best_score": score,
            "best_params": {"model_name": f"{label}: {result.best_model}", "score_metric": metric,
                            "score_source": source},
            "mlflow_run_id": run_id, "mlflow_experiment": experiment, "model_summaries": summaries,
            "eval_metrics": metrics or None, "consumption_code": code, "holdout_id": holdout_id,
        })
    finally:
        shutil.rmtree(base_dir, ignore_errors=True)
