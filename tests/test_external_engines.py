"""Every row of the engine catalog, trained for real through the job manager.

Each case submits the job the wizard would submit, waits for the spawned process, and then
loads the logged model the way the registry does. Marked `engine`: the default run skips it
(minutes of real training); CI has a job for it, and `pytest -m engine` runs it here.
"""
import os
import time

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.engines.external import catalog
from src.engines.external.runner import signature_frame
from src.tracking.manager import JobStatus, TrainingJobManager

pytestmark = pytest.mark.engine

RNG = np.random.default_rng(7)


def _features(rows):
    """Numbers, whole numbers, categories, booleans and gaps: what a real CSV looks like."""
    frame = pd.DataFrame({
        "x0": RNG.normal(size=rows),
        "x1": RNG.normal(size=rows),
        "count": RNG.integers(0, 50, size=rows),
        "city": RNG.choice(["Recife", "São Paulo", "Porto Alegre"], size=rows),
        "member": RNG.integers(0, 2, size=rows).astype(bool),
    })
    frame.loc[::17, "x1"] = np.nan
    frame.loc[::23, "city"] = None
    return frame


def _signal(frame):
    return frame["x0"] * 2 + (frame["city"] == "Recife") * 1.5 + frame["member"] * 0.5 + frame["count"] / 40


def _images(folder, per_class=12):
    from PIL import Image

    paths = []
    for name, colour in (("red", (200, 40, 40)), ("blue", (40, 40, 200))):
        os.makedirs(folder / name, exist_ok=True)
        for index in range(per_class):
            noise = RNG.integers(0, 40, size=(48, 48, 3))
            Image.fromarray(np.clip(np.array(colour) + noise, 0, 255).astype("uint8")).save(
                folder / name / f"{name}_{index}.png")
            paths.append((f"{name}/{name}_{index}.png", name))
    return paths


def build_config(engine, data_type, task, tmp_path):
    # AutoGluon updates a language model once per 128 rows: with fewer rows it barely learns.
    rows = 640 if data_type in (catalog.TEXT, catalog.MULTIMODAL) else 160
    config = {"type": "external", "engine": engine, "task": task, "data_type": data_type, "time_budget": 20,
              "experiment_name": "engines", "random_state": 42,
              "optimization_metric": {"classification": "accuracy", "regression": "rmse"}.get(task)}
    if data_type == catalog.IMAGE:
        paths = _images(tmp_path / "images")
        config.update(image_dir=str(tmp_path / "images"), time_budget=60, test_size=0.25)
        if task == "image_multi_label":
            table = pd.DataFrame({"file": [p for p, _ in paths], "warm": [int(n == "red") for _, n in paths],
                                  "odd": [i % 2 for i in range(len(paths))]})
            table.to_csv(tmp_path / "labels.csv", index=False)
            config["label_csv"] = str(tmp_path / "labels.csv")
        return config

    if task == "forecast":
        frame = pd.DataFrame({"day": pd.date_range("2024-01-01", periods=rows, freq="D")})
        frame["y"] = 30 + np.sin(np.arange(rows) / 7 * 2 * np.pi) * 3 + RNG.normal(scale=0.3, size=rows)
        config.update(date_col="day", forecast_horizon=7)
    elif task == "ranking":
        frame = _features(rows).assign(query=np.repeat(np.arange(rows // 8), 8))
        frame["y"] = pd.cut(_signal(frame), 4, labels=False)
        config["group_col"] = "query"
    elif data_type in (catalog.TEXT, catalog.MULTIMODAL):
        good = ["wonderful", "a delight", "warm and sharp"]
        bad = ["a dull mess", "lifeless", "slow and cold"]
        label = np.arange(rows) % 2
        frame = pd.DataFrame({"review": [
            f"The film number {i} was {RNG.choice(good if label[i] else bad)} from the first scene to the last"
            for i in range(rows)]})
        config.update(selected_nlp_cols=["review"], time_budget=240)
        if data_type == catalog.MULTIMODAL:
            paths = _images(tmp_path / "images")
            reds, blues = [p for p, n in paths if n == "red"], [p for p, n in paths if n == "blue"]
            frame["photo"] = [RNG.choice(reds if value else blues) for value in label]
            frame["price"] = RNG.normal(size=rows)
            config.update(image_columns=["photo"], image_dir=str(tmp_path / "images"))
        frame["y"] = (np.where(label, "good", "bad") if task == "classification"
                      else label * 4.0 + RNG.normal(scale=0.2, size=rows))
    else:
        frame = _features(rows)
        signal = _signal(frame) + RNG.normal(scale=0.2, size=rows)
        if task == "classification":
            # H2O and Lale hand labels back as text or codes; whole-number labels prove the
            # original type survives the round trip.
            frame["y"] = pd.cut(signal, 3, labels=[10, 20, 30]).astype(int)
        elif task == "regression":
            frame["y"] = signal
        else:
            frame["a"], frame["b"] = signal, _signal(frame) - frame["x0"]
            if task != "multi_regression":
                frame["a"] = (frame["a"] > frame["a"].median()).astype(int)
                frame["b"] = (frame["b"] > frame["b"].median()).astype(int)
    target = ["a", "b"] if "a" in frame.columns else "y"
    cut = rows * 3 // 4
    config.update(target=target, train_df=frame.iloc[:cut].reset_index(drop=True),
                  test_df=frame.iloc[cut:].reset_index(drop=True))
    return config


def run_job(config, tmp_path, timeout=900):
    config["mlflow_tracking_uri"] = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(config["mlflow_tracking_uri"])
    mlflow.create_experiment("engines", artifact_location=(tmp_path / "artifacts").as_uri())
    manager = TrainingJobManager()
    job = manager.get_job(manager.submit_job(config, name="case"))
    deadline = time.time() + timeout
    while job.is_active() and time.time() < deadline:
        time.sleep(1)
        manager.poll_updates()
    if job.is_active():
        manager.cancel_job(job.job_id)
    assert job.status == JobStatus.COMPLETED, "\n".join(job.logs[-40:])
    return job


ROWS = [pytest.param(engine, data_type, task, id=f"{engine}-{data_type}-{task}")
        for engine, info in catalog.ENGINES.items() for data_type, task in info.rows]


@pytest.mark.parametrize("engine,data_type,task", ROWS)
def test_engine_trains_scores_and_serves(engine, data_type, task, tmp_path):
    reason = catalog.unavailable_reason(engine, task, data_type)
    if reason:
        pytest.skip(reason)
    config = build_config(engine, data_type, task, tmp_path)
    job = run_job(config, tmp_path)

    metrics = job.config["eval_metrics"]
    assert metrics and all(np.isfinite(v) for v in metrics.values() if isinstance(v, float))
    if task == "classification":
        assert metrics["accuracy"] > 0.6 and "roc_auc" in metrics
    if task in ("regression", "multi_regression"):
        assert metrics["r2"] > 0.3
    assert job.report_data and job.model_summaries
    assert not os.path.exists(job.config.get("work_dir", "")), "the working folder was left behind"

    # Registry path: register, load by name, predict rows in the declared types.
    version = mlflow.register_model(f"runs:/{job.mlflow_run_id}/model", "case")
    model = mlflow.pyfunc.load_model(f"models:/case/{version.version}")
    schema = model.unwrap_python_model().manifest["features"]
    if data_type == catalog.IMAGE:
        import base64
        source = next((tmp_path / "images" / "red").glob("*.png"))
        rows = pd.DataFrame({"image": [str(source), base64.b64encode(source.read_bytes()).decode()]})
    else:
        rows = config["test_df"].head(3)
        if data_type == catalog.MULTIMODAL:
            rows = rows.assign(photo=[str(tmp_path / "images" / p) for p in rows["photo"]])
        rows = signature_frame(rows, schema)
    predicted = model.predict(rows)
    assert len(predicted) == len(rows)
    if isinstance(job.config.get("target"), list) or task == "image_multi_label":
        assert isinstance(predicted, pd.DataFrame) and predicted.shape[1] == 2
    if task == "classification" and data_type == catalog.TABULAR:
        assert set(predicted) <= {10, 20, 30}
        table = model.predict(rows, params={"probabilities": True})
        assert np.allclose(table.sum(axis=1), 1, atol=1e-3)
        # One JSON record with a gap, as an API caller sends it.
        one = rows.head(1).assign(x1=np.nan, city=None)
        assert len(model.predict(one)) == 1


def _families(pid):
    import psutil
    root = psutil.Process(pid)
    return [root, *root.children(recursive=True)]


def test_cancelling_h2o_stops_java_and_closes_the_run(tmp_path):
    import psutil

    reason = catalog.unavailable_reason("h2o", "classification", "tabular")
    if reason:
        pytest.skip(reason)
    config = build_config("h2o", "tabular", "classification", tmp_path) | {"time_budget": 300}
    config["mlflow_tracking_uri"] = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(config["mlflow_tracking_uri"])
    manager = TrainingJobManager()
    job = manager.get_job(manager.submit_job(config))
    family = []
    deadline = time.time() + 120
    while time.time() < deadline and not any("java" in p.name().lower() for p in family):
        time.sleep(1)
        manager.poll_updates()
        assert job.is_active(), job.logs[-20:]
        family = _families(job._process.pid)
    assert any("java" in p.name().lower() for p in family)
    work_dir = job.config["work_dir"]

    manager.cancel_job(job.job_id)
    assert job.status == JobStatus.CANCELLED
    assert not any(psutil.pid_exists(p.pid) and p.is_running() for p in family)
    assert not os.path.exists(work_dir)
    assert mlflow.get_run(job._open_run_id).info.status == "KILLED"


def _estimator_cases():
    from src.engines.external.flaml_engine import estimators_for
    return [pytest.param(task, name, id=f"{task}-{name}")
            for task in ("classification", "regression", "forecast", "ranking") for name in estimators_for(task)]


@pytest.mark.parametrize("task,estimator", _estimator_cases())
def test_flaml_trains_with_every_estimator_offered(task, estimator, tmp_path):
    """The wizard offers these one by one, so each has to train alone."""
    from src.engines.external import runner

    config = build_config("flaml", "tabular", task, tmp_path) | {
        "time_budget": 10, "engine_options": {"estimators": [estimator]}}
    spec, _, _ = runner.prepare(config, str(tmp_path))
    from src.engines.external import flaml_engine
    result = flaml_engine.train(spec, str(tmp_path))
    assert result.best_model == estimator


def test_h2o_respects_its_search_options(tmp_path):
    reason = catalog.unavailable_reason("h2o", "classification", "tabular")
    if reason:
        pytest.skip(reason)
    config = build_config("h2o", "tabular", "classification", tmp_path) | {"time_budget": 60, "engine_options": {
        "max_models": 2, "exclude_algos": ["GBM", "XGBoost", "StackedEnsemble", "DeepLearning"],
        "balance_classes": True}}
    job = run_job(config, tmp_path)
    board = mlflow.artifacts.load_text(f"runs:/{job.mlflow_run_id}/leaderboard.csv").splitlines()[1:]
    assert 1 <= len(board) <= 2
    assert all(row.startswith(("DRF", "GLM", "XRT")) for row in board), board
    assert mlflow.get_run(job.mlflow_run_id).data.params["option_max_models"] == "2"


@pytest.mark.parametrize("engine,options", [
    ("flaml", {"max_iter": 12}), ("h2o", {"max_models": 2, "exclude_algos": ["DeepLearning", "StackedEnsemble"]}),
])
def test_search_without_a_time_limit_ends_by_itself(engine, options, tmp_path):
    reason = catalog.unavailable_reason(engine, "classification", "tabular")
    if reason:
        pytest.skip(reason)
    config = build_config(engine, "tabular", "classification", tmp_path) | {"time_budget": 0, "engine_options": options}
    job = run_job(config, tmp_path)
    assert mlflow.get_run(job.mlflow_run_id).data.params["time_budget_s"] == "no limit"
