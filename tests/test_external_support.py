"""The parts around the external engines that need no engine: catalog, schema, serving, UI."""
import base64
import io
import json
import os
import subprocess
import sys
import textwrap
import time
import zipfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest

from src.engines.external import catalog, images, runner, serving_model
from src.engines.external.base import TrainResult, TrainSpec
from src.engines.metrics import holdout_metrics, holdout_signature
from src.tracking.manager import JobStatus, TrainingJob, TrainingJobManager
from src.ui import external

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app.py"


# ── Catalog ─────────────────────────────────────────────────────────────────────────────
def test_blocked_engines_are_reported_with_the_reason(monkeypatch):
    monkeypatch.setattr(catalog, "_importable", lambda module: module != "lale")
    monkeypatch.setattr(catalog, "java_available", lambda: False)
    usable, blocked = catalog.engines_for("classification", "tabular")
    assert usable == ["autogluon", "flaml"]
    assert "Java" in blocked["h2o"] and "not installed" in blocked["lale"]
    assert catalog.engines_for("clustering", "tabular") == ([], {})


def test_every_catalog_task_has_a_metric_the_holdout_reports():
    for info in catalog.ENGINES.values():
        for _, task in info.rows:
            assert runner.DEFAULT_METRIC[task] in external.SCORE_METRICS[task]


# ── Metrics shared with the Studio engine ───────────────────────────────────────────────
def test_binary_roc_auc_and_log_loss_are_real_numbers():
    truth = np.array(["no", "yes", "no", "yes"])
    good = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
    metrics = holdout_metrics("classification", truth, np.array(["no", "yes", "no", "yes"]), good, ["no", "yes"])
    assert metrics["roc_auc"] == 1.0 and 0 < metrics["log_loss"] < 0.5
    swapped = holdout_metrics("classification", truth, truth, good[:, ::-1], ["yes", "no"])
    assert swapped["roc_auc"] == 1.0, "the column order must follow the labels, not be assumed"


def test_undefined_metrics_are_left_out():
    metrics = holdout_metrics("classification", ["a", "a"], ["a", "a"], np.array([[1, 0], [1, 0]]), ["a", "b"])
    assert "roc_auc" not in metrics and metrics["accuracy"] == 1.0


def test_studio_trainer_reports_the_auc_of_its_model():
    from sklearn.linear_model import LogisticRegression

    from src.engines.classical import AutoMLTrainer

    features = np.linspace(-1, 1, 80).reshape(-1, 1)
    target = (features.ravel() > 0).astype(int)
    trainer = AutoMLTrainer(task_type="classification")
    trainer.best_model = LogisticRegression().fit(features, target)
    result = trainer.evaluate(features, target)
    metrics = result[0] if isinstance(result, tuple) else result
    assert metrics["roc_auc"] > 0.99 and metrics["log_loss"] > 0


def test_holdout_signature_identifies_the_rows():
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", None]})
    assert holdout_signature(frame, "a") == holdout_signature(frame.copy()[["b", "a"]], "a")
    assert holdout_signature(frame, "a") != holdout_signature(frame, "b")
    assert holdout_signature(frame, "a") != holdout_signature(frame.assign(a=[1, 3]), "a")
    assert holdout_signature(frame.head(0), "a") is None


# ── Schema ──────────────────────────────────────────────────────────────────────────────
def test_schema_turns_json_types_back_into_training_types():
    frame = pd.DataFrame({"n": [1, 2, 3], "x": [0.5, np.nan, 2], "flag": [True, False, True],
                          "day": pd.to_datetime(["2024-01-01"] * 3), "city": ["a", None, "b"]})
    schema = runner.build_schema(frame)
    prepared = serving_model.apply_schema(frame, schema)
    sent = json.loads(runner.signature_frame(frame, schema).to_json(orient="records"))
    received = serving_model.apply_schema(pd.DataFrame(sent), schema)
    pd.testing.assert_frame_equal(prepared, received)


def test_missing_columns_are_named():
    with pytest.raises(ValueError, match="Missing columns: b"):
        serving_model.apply_schema(pd.DataFrame({"a": [1]}), [{"name": "a", "kind": "integer"}, {"name": "b", "kind": "string"}])


def test_prepare_rejects_what_an_engine_cannot_train(tmp_path):
    base = {"engine": "flaml", "task": "classification", "data_type": "tabular", "target": "y",
            "train_df": pd.DataFrame({"a": range(20), "y": [1] * 20})}
    with pytest.raises(ValueError, match="single class"):
        runner.prepare(base, str(tmp_path))
    with pytest.raises(ValueError, match="does not train"):
        runner.prepare({**base, "task": "clustering"}, str(tmp_path))
    with pytest.raises(ValueError, match="at least 10"):
        runner.prepare({**base, "train_df": base["train_df"].head(5)}, str(tmp_path))


def test_labels_that_became_floats_are_whole_numbers_again(tmp_path):
    frame = pd.DataFrame({"a": range(21), "y": [0.0, 1.0] * 10 + [np.nan]})
    spec, _, _ = runner.prepare({"engine": "flaml", "task": "classification", "target": "y", "train_df": frame}, str(tmp_path))
    assert sorted(spec.frame["y"].unique()) == [0, 1] and spec.frame["y"].dtype == "int64" and len(spec.frame) == 20


# ── Images ──────────────────────────────────────────────────────────────────────────────
def _png(colour=(255, 0, 0)):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def test_archive_layouts(tmp_path):
    archive = tmp_path / "set.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for name in ("root/cats/1.png", "root/dogs/1.png", "root/dogs/2.png"):
            handle.writestr(name, _png())
        handle.writestr("root/run.py", "print('never extracted')")
    folder = images.extract_archive(str(archive), str(tmp_path / "out"))
    frame = images.frame_from_class_folders(folder)
    assert frame["label"].value_counts().to_dict() == {"dogs": 2, "cats": 1}
    assert not list((tmp_path / "out").rglob("*.py"))
    paths = images.resolve_paths(pd.Series(["root/cats/1.png", "dogs/2.png", "2.png"]), folder)
    assert all(os.path.isfile(path) for path in paths)
    with pytest.raises(ValueError, match="1.png"):
        images.resolve_paths(pd.Series(["1.png"]), folder)  # in both folders: ambiguous


def test_archive_cannot_write_outside_its_folder(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../escaped.png", _png())
    with pytest.raises(ValueError, match="outside"):
        images.extract_archive(str(archive), str(tmp_path / "out"))
    assert not (tmp_path / "escaped.png").exists()


def test_image_values_accept_paths_and_base64_only(tmp_path):
    (tmp_path / "a.png").write_bytes(_png())
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    encoded = base64.b64encode(_png()).decode()
    with serving_model._ImageFiles(["image"]) as files:
        frame = files.resolve(pd.DataFrame({"image": [str(tmp_path / "a.png"), encoded, "data:image/png;base64," + encoded]}))
        assert all(os.path.isfile(path) for path in frame["image"])
        for value in (str(tmp_path / "secret.txt"), base64.b64encode(b"GIF89a").decode(), None):
            with pytest.raises(ValueError, match="PNG or JPEG"):
                files.resolve(pd.DataFrame({"image": [value]}))
    assert not os.path.exists(frame["image"][1])


# ── A logged model, without any engine installed ────────────────────────────────────────
@pytest.fixture
def registered(tmp_path, monkeypatch):
    """A scikit-learn model in the layout of the Lale engine: the same code path serves it."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import LabelEncoder

    from src.engines.external.lale_engine import _encoder

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    frame = pd.DataFrame({"x": np.linspace(-1, 1, 60), "n": range(60), "city": ["a", "b", "c"] * 20})
    frame["y"] = np.where(frame["x"] > 0, "yes", "no")
    spec, _, schema = runner.prepare({"engine": "lale", "task": "classification", "target": "y", "train_df": frame},
                                     str(tmp_path))
    encoder = _encoder(spec.frame[spec.features])
    labels = LabelEncoder().fit(spec.frame["y"])
    model = LogisticRegression(max_iter=1000).fit(encoder.fit_transform(spec.frame[spec.features]),
                                                  labels.transform(spec.frame["y"]))
    folder = tmp_path / "model"
    folder.mkdir()
    joblib.dump({"encoder": encoder, "model": model, "label_encoder": labels}, folder / "target_0.joblib")
    result = TrainResult("test", pd.DataFrame(), serving={"files": {"y": "target_0.joblib"}}, packages=["scikit-learn"])
    runner._write_manifest({"engine": "lale"}, spec, result, schema, str(folder))
    experiment = mlflow.create_experiment("e", artifact_location=(tmp_path / "artifacts").as_uri())
    with mlflow.start_run(experiment_id=experiment) as run:
        mlflow.set_tags({"external_engine": "true", "logged_model_artifact_path": "model"})
        runner._log_model(result, str(folder), schema, spec, "lale")
    from src.tracking.mlflow import register_model_from_run

    assert register_model_from_run(run.info.run_id, "ext")
    yield frame
    mlflow.set_tracking_uri(previous)


def test_registry_pages_can_call_an_external_model(registered):
    from src.tracking.mlflow import load_registered_model

    model = load_registered_model("ext")
    rows = registered.drop(columns="y").iloc[[0, -1]]
    assert list(model.predict(rows)) == ["no", "yes"]
    assert list(model.classes_) == ["no", "yes"] and np.allclose(model.predict_proba(rows).sum(axis=1), 1)
    assert model.manifest["features"][2]["values"] == ["a", "b", "c"]


def test_exported_bundle_answers_without_the_studio(registered, tmp_path, monkeypatch):
    """The generated app runs in its own folder, in a process that cannot import `src`."""
    from src.core.api_exporter import build_bundle_dir

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    build_bundle_dir("ext", "1", str(bundle))
    assert "default-jre-headless" not in (bundle / "Dockerfile").read_text(encoding="utf-8")
    script = textwrap.dedent("""
        import importlib.util, json
        assert importlib.util.find_spec("src") is None
        from fastapi.testclient import TestClient
        from app import app
        client = TestClient(app)
        good = client.post("/predict", json={"x": 1, "n": 59, "city": None})
        bad = client.post("/predict", json={"x": 0.9})
        print(json.dumps([client.get("/health").json(), good.json(), bad.status_code]))
    """)
    environment = {**os.environ, "PYTHONPATH": ""}
    done = subprocess.run([sys.executable, "-c", script], cwd=bundle, env=environment, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    health, answer, bad_status = json.loads(done.stdout.strip().splitlines()[-1])
    assert health["model_loaded"] and answer == {"predictions": ["yes"]} and bad_status == 400


# ── Jobs ────────────────────────────────────────────────────────────────────────────────
def test_external_jobs_fail_with_a_clear_message_and_leave_nothing_behind(tmp_path):
    manager = TrainingJobManager()
    job = manager.get_job(manager.submit_job({
        "type": "external", "engine": "flaml", "task": "classification", "data_type": "tabular", "target": "y",
        "train_df": pd.DataFrame({"a": range(20), "y": [1] * 20}),
        "mlflow_tracking_uri": f"sqlite:///{(tmp_path / 'm.db').as_posix()}"}))
    assert not job.can_pause
    deadline = time.time() + 120
    while job.is_active() and time.time() < deadline:
        time.sleep(0.5)
        manager.poll_updates()
    assert job.status == JobStatus.FAILED, job.logs
    assert not os.path.exists(job.config["work_dir"])


def test_jobs_stop_when_the_app_dies(tmp_path):
    """Jobs are not daemon processes, so nothing but our own watcher ends them."""
    import psutil

    script = tmp_path / "app_that_dies.py"
    script.write_text(textwrap.dedent(f"""
        import os, sys, time
        sys.path.insert(0, {str(ROOT)!r})
        import multiprocessing as mp

        def job(path):
            from src.tracking.manager import _exit_with_parent
            _exit_with_parent()
            open(path, "w").write(str(os.getpid()))
            time.sleep(300)

        if __name__ == "__main__":
            path = sys.argv[1]
            mp.get_context("spawn").Process(target=job, args=(path,), daemon=False).start()
            while not os.path.exists(path) or not open(path).read():
                time.sleep(0.2)
            os._exit(1)
    """), encoding="utf-8")
    marker = tmp_path / "pid"
    subprocess.run([sys.executable, str(script), str(marker)], timeout=180)
    pid = int(marker.read_text())
    deadline = time.time() + 20
    while psutil.pid_exists(pid) and time.time() < deadline:
        time.sleep(0.5)
    assert not psutil.pid_exists(pid)


# ── Interface ───────────────────────────────────────────────────────────────────────────
def _finished_job(name, engine, holdout, accuracy):
    job = TrainingJob(job_id=name, name=name, config={
        "type": "external" if engine != "studio" else "automl", "engine": engine if engine != "studio" else None,
        "task": "classification", "target": "y", "eval_metrics": {"accuracy": accuracy, "confusion_matrix": [[1]]}})
    job.status, job.holdout_id = JobStatus.COMPLETED, holdout
    return job


def test_only_jobs_with_the_same_holdout_are_compared():
    jobs = [_finished_job("a", "studio", "h1", 0.8), _finished_job("b", "flaml", "h1", 0.9),
            _finished_job("c", "lale", "h2", 0.99)]
    tables = external.comparison_tables(jobs)
    assert len(tables) == 1
    table = next(iter(tables.values()))
    assert list(table["Experiment"]) == ["b", "a"] and "confusion_matrix" not in table.columns


def test_missing_settings_are_explained(monkeypatch):
    monkeypatch.setattr(catalog, "unavailable_reason", lambda *_: None)
    ranking = {"engine": "flaml", "task": "ranking", "data_type": "tabular"}
    assert "query" in external.problem(ranking)
    assert external.is_ready({**ranking, "group_col": "q"})
    mixed = {"engine": "autogluon", "task": "classification", "data_type": "multimodal", "image_columns": ["photo"]}
    assert "ZIP" in external.problem(mixed)
    assert "partly labeled" in external.problem({"engine": "flaml", "semi_supervised": True})


class _Recorder(TrainingJobManager):
    def __init__(self):
        super().__init__()
        self.submitted = []

    def submit_job(self, config, name=None):
        self.submitted.append(config)
        return "test"


def test_wizard_submits_an_external_job(tmp_path, monkeypatch):
    """Walk the wizard from the engine choice to the submitted configuration."""
    from streamlit.testing.v1 import AppTest

    from src.core.data_lake import DataLake

    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame({"x": np.linspace(0, 1, 50), "y": ["a", "b"] * 25})
    version = Path(DataLake("./data_lake").save_dataframe(frame, "demo")).name
    at = AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["main_nav"] = "⚙️ AutoML"
    at.session_state["automl_step"] = 2
    at.session_state["job_manager"] = recorder = _Recorder()
    at.session_state["automl_config"] = {
        "ds_list": ["demo"], "task": "classification", "target": "y", "data_type": "tabular",
        "selected_configs": [{"name": "demo", "version": version, "split": 80, "split_strategy": "Random"}],
    }
    at.run()
    at.radio(key="wiz_model_source").set_value(external.MODEL_SOURCE).run()
    assert not at.exception, [e.value for e in at.exception]
    at.radio(key="wiz_ext_engine").set_value("flaml").run()
    at.number_input(key="wiz_ext_budget").set_value(60).run()
    at.button(key="step2_next_external").click().run()
    at.button(key="wiz_load_btn").click().run()
    at.button(key="wiz_submit_btn").click().run()
    assert not at.exception, [e.value for e in at.exception]
    job = recorder.submitted[0]
    assert (job["type"], job["engine"], job["time_budget"], job["optimization_metric"]) == ("external", "flaml", 60, "accuracy")
    assert len(job["train_df"]) == 40 and len(job["test_df"]) == 10


def test_loaded_rows_are_dropped_when_the_dataset_changes(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["main_nav"] = "⚙️ AutoML"
    at.session_state["automl_step"] = 6
    at.session_state["train_df"] = pd.DataFrame({"old": [1], "y": [1]})
    at.session_state["current_task"] = "classification"
    at.session_state["train_df_key"] = "another dataset"
    at.session_state["automl_config"] = {"ds_list": ["new"], "task": "classification", "target": "y",
                                         "selected_configs": [{"name": "new", "version": "v", "split": 80}]}
    at.run()
    assert "train_df" not in at.session_state
    assert at.button(key="wiz_load_btn")


@pytest.mark.parametrize("engine,task,extra", [
    ("autogluon", "classification", {}), ("flaml", "forecast", {"date_col": "d"}), ("flaml", "ranking", {"group_col": "q"}),
    ("h2o", "regression", {}), ("lale", "classification", {}), ("autogluon", "regression", {"data_type": "multimodal"}),
    ("autogluon", "image_classification", {"data_type": "image"}),
    ("flaml", "classification", {"time_budget": None, "options": {"max_iter": 5}}), ("lale", "multi_regression", {"time_budget": None}),
    ("h2o", "multi_task", {"time_budget": None, "options": {"max_models": 3}}),
])
def test_generated_notebooks_are_valid_python(engine, task, extra, tmp_path):
    import ast

    import nbformat

    from src.core.notebook_generator import generate_external_notebook

    spec = TrainSpec(task=task, data_type=extra.pop("data_type", "tabular"), frame=pd.DataFrame({"a": [1]}),
                     features=["a", "it's"], targets=["y"], work_dir="", **extra)
    path = generate_external_notebook({"engine": engine}, spec, "best", str(tmp_path / "n.ipynb"))
    for cell in nbformat.read(path, as_version=4).cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)


def test_occlusion_map_finds_the_region_the_model_looks_at():
    import io

    from PIL import Image

    from src.engines.external.saliency import occlusion_map

    class LooksAtTopLeft:
        classes_ = np.array(["other", "red"])

        def predict_proba(self, rows):
            corner = [np.asarray(Image.open(io.BytesIO(base64.b64decode(v))))[:8, :8].mean(axis=(0, 1)) for v in rows["image"]]
            red = np.array([c[0] / 255 if c[1] < 100 else 0.1 for c in corner])
            return np.column_stack([1 - red, red])

    picture = np.zeros((64, 96, 3), dtype="uint8")
    picture[:, :, 0] = 230
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")
    overlay, winner, drops = occlusion_map(LooksAtTopLeft(), buffer.getvalue())
    assert winner == "red" and overlay.size == (96, 64)
    assert drops[0, 0] > 0 and np.count_nonzero(drops) == 1


def test_a_refused_job_leaves_no_working_folder(tmp_path):
    from queue import Queue

    from src.tracking.manager import _training_worker

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    messages = Queue()
    _training_worker({"type": "external", "engine": "flaml", "task": "no-such-task", "data_type": "tabular",
                      "work_dir": str(work_dir)}, Queue(), messages, None)
    assert not work_dir.exists()
    assert [message["type"] for message in messages.queue] == ["error"]
