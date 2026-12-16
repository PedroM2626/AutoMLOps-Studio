"""Excel files, settings of the external engines, strict cross-validation and DFS on new rows."""
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from streamlit.testing.v1 import AppTest

from src.core.data_lake import DataLake
from src.core.processor import AutoMLDataProcessor
from src.engines.classical import AutoMLTrainer
from src.engines.external import flaml_engine, h2o_engine
from src.engines.external.base import TrainSpec
from src.ui import external

APP = Path(__file__).resolve().parent.parent / "app.py"


def _workbook(**sheets) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


# ── Excel ───────────────────────────────────────────────────────────────────────────────
def test_data_lake_reads_a_workbook(tmp_path):
    lake = DataLake(tmp_path)
    frame = pd.DataFrame({"day": pd.to_datetime(["2026-01-01", "2026-01-02"]), "v": [1.5, 2.5]})
    version = Path(lake.save_raw_file(_workbook(one=frame), "book", "Book.XLSX")).name
    pd.testing.assert_frame_equal(lake.load_version("book", version), frame, check_dtype=False)
    assert len(lake.load_version("book", version, nrows=1)) == 1


def test_uploaded_workbook_is_saved_as_csv_from_the_chosen_sheet(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(APP), default_timeout=90)
    at.run()
    at.sidebar.radio[0].set_value(next(o for o in at.sidebar.radio[0].options if "Data" in o)).run()
    book = _workbook(first=pd.DataFrame({"a": [1]}), second=pd.DataFrame({"b": [7, 8]}))
    at.file_uploader[0].upload("Sales.XLSX", book, "application/vnd.ms-excel").run()
    at.selectbox(key="sheet_Sales.XLSX").set_value("second").run()
    at.button(key="save_Sales.XLSX").click().run()
    assert not at.exception
    saved = list((tmp_path / "data_lake" / "Sales").iterdir())
    assert [path.suffix for path in saved] == [".csv"]
    assert pd.read_csv(saved[0])["b"].tolist() == [7, 8]


# ── Engine settings ─────────────────────────────────────────────────────────────────────
def _spec(task="classification", **options):
    frame = pd.DataFrame({"x": range(20), "y": [0, 1] * 10})
    return TrainSpec(task=task, data_type="tabular", frame=frame, features=["x"], targets=["y"], work_dir=".",
                     options=options)


def test_h2o_search_options():
    assert h2o_engine._search_options(_spec()) == {}
    chosen = _spec(max_models=3, exclude_algos=["XGBoost"], balance_classes=True)
    assert h2o_engine._search_options(chosen) == {
        "max_models": 3, "exclude_algos": ["XGBoost"], "balance_classes": True}
    assert "balance_classes" not in h2o_engine._search_options(_spec("regression", balance_classes=True))
    with pytest.raises(ValueError, match="at least one"):
        h2o_engine._search_options(_spec(exclude_algos=list(h2o_engine.BASE_ALGORITHMS)))
    with pytest.raises(ValueError, match="GLRM"):
        h2o_engine._search_options(_spec(exclude_algos=["GLRM"]))


def test_flaml_refuses_a_learner_the_task_cannot_use(tmp_path):
    with pytest.raises(ValueError, match="lrl1"):
        flaml_engine.train(_spec("regression", estimators=["lrl1"]), str(tmp_path))


def test_only_the_settings_of_the_chosen_engine_reach_the_job():
    cfg = {"engine": "flaml", "engine_options": {"flaml": {"estimators": ["rf"]}, "h2o": {"max_models": 4}}}
    assert external.job_settings(cfg)["engine_options"] == {"estimators": ["rf"]}
    assert external.job_settings({**cfg, "engine": "h2o"})["engine_options"] == {"max_models": 4}
    assert external.job_settings({**cfg, "engine": "lale"})["engine_options"] == {}


# ── Strict CV ───────────────────────────────────────────────────────────────────────────
def _rows(rows=90):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=rows), "b": rng.normal(size=rows), "c": rng.choice(["u", "v"], rows)})
    frame.loc[::9, "a"] = np.nan
    frame["y"] = np.where(frame["b"] + (frame["c"] == "u") > 0.5, "yes", "no")
    return frame.sample(frac=1, random_state=1)  # an index that is not 0..n


def _trainer(processor, raw):
    trainer = AutoMLTrainer(task_type="classification")
    trainer.processor, trainer.X_raw = processor, raw
    return trainer


def test_strict_cv_fits_the_preprocessing_on_the_training_folds_only():
    raw, seen = _rows(), []

    class Spy(AutoMLDataProcessor):
        def fit_transform(self, df, nlp_cols=None):
            seen.append(set(df.index))
            return super().fit_transform(df, nlp_cols)

        def transform(self, df):
            assert not seen[-1] & set(df.index), "the scored rows took part in the fit"
            return super().transform(df)

    processor = Spy(target_column="y", task_type="classification")
    X, y = processor.fit_transform(raw.copy())
    seen.clear()
    folds = StratifiedKFold(3, shuffle=True, random_state=0)
    strict = _trainer(processor, raw)._strict_cross_validate(LogisticRegression(), folds, y, ["accuracy", "roc_auc_ovr"])
    usual = cross_validate(LogisticRegression(), X, y, cv=folds, scoring=["accuracy", "roc_auc_ovr"])
    assert len(seen) == 3 and len(strict["test_accuracy"]) == 3
    assert strict["test_accuracy"].mean() == pytest.approx(usual["test_accuracy"].mean(), abs=0.1)


def test_strict_cv_keeps_the_text_columns():
    raw = pd.DataFrame({"t": ["good film", "bad film"] * 20, "y": [1, 0] * 20})
    processor = AutoMLDataProcessor(target_column="y", task_type="classification")
    _, y = processor.fit_transform(raw.copy(), nlp_cols=["t"])
    result = _trainer(processor, raw)._strict_cross_validate(
        LogisticRegression(), StratifiedKFold(2), y, ["accuracy"])
    assert result["test_accuracy"].mean() == 1


@pytest.mark.parametrize("strategy,dfs", [("cv", False), ("stratified_cv", False), ("stratified_cv", True)])
def test_training_with_strict_cv(strategy, dfs, tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    raw = _rows()
    processor = AutoMLDataProcessor(target_column="y", task_type="classification", enable_dfs=dfs)
    X, y = processor.fit_transform(raw.copy())
    trainer, calls = AutoMLTrainer(task_type="classification", use_ensemble=False), []
    original = trainer._strict_cross_validate
    monkeypatch.setattr(trainer, "_strict_cross_validate", lambda *a: calls.append(1) or original(*a))
    trainer.train(X, y, n_trials=2, selected_models=["logistic_regression"], validation_strategy=strategy,
                  validation_params={"folds": 3}, X_raw=raw, processor=processor, strict_cv=True)
    assert calls and trainer.best_score > 0.6


@pytest.mark.parametrize("task,target", [("regression", "y"), ("multi_regression", ["y", "z"])])
def test_strict_cv_on_numeric_targets(task, target, tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    raw = _rows()
    raw["y"], raw["z"] = raw["b"] * 2, raw["b"] - 1
    raw = raw if task == "multi_regression" else raw.drop(columns="z")
    processor = AutoMLDataProcessor(target_column=target, task_type=task)
    X, y = processor.fit_transform(raw.copy())
    trainer, calls = AutoMLTrainer(task_type=task, use_ensemble=False), []
    original = trainer._strict_cross_validate
    monkeypatch.setattr(trainer, "_strict_cross_validate", lambda *a: calls.append(1) or original(*a))
    model = trainer.get_available_models()[0] if task == "multi_regression" else "linear_regression"
    trainer.train(X, y, n_trials=1, selected_models=[model], validation_strategy="cv", optimization_metric="r2",
                  validation_params={"folds": 3}, X_raw=raw, processor=processor, strict_cv=True)
    assert calls and trainer.best_score > 0.5


# ── Deep Feature Synthesis ──────────────────────────────────────────────────────────────
def test_synthesized_features_are_recomputed_for_new_rows():
    raw = _rows()
    processor = AutoMLDataProcessor(target_column="y", task_type="classification", enable_dfs=True)
    X, _ = processor.fit_transform(raw.iloc[:60].copy())
    again = pickle.loads(pickle.dumps(processor))
    assert np.allclose(again.transform(raw.iloc[:60].copy())[0], X)
    assert again.transform(raw.iloc[60:].copy())[0].shape == (30, X.shape[1])


# ── No time limit and several targets ───────────────────────────────────────────────────
def test_no_limit_reaches_the_engine_as_no_limit(tmp_path):
    from src.engines.external import runner

    for asked, seconds in ((0, None), (None, 120), (90, 90)):
        config = {"engine": "flaml", "task": "multi_label", "target": ["y", "z"], "time_budget": asked,
                  "train_df": pd.DataFrame({"x": range(20), "y": [0, 1] * 10, "z": [1, 0] * 10})}
        spec, _, _ = runner.prepare(config, str(tmp_path))
        assert spec.time_budget == seconds
        assert spec.budget_per_target == (seconds and seconds // 2)


def test_no_limit_in_the_wizard():
    cfg = {"engine": "h2o", "task": "multi_task", "engine_no_limit": True, "engine_time_budget": 60}
    assert external.job_settings(cfg)["time_budget"] == 0
    assert external.job_settings({**cfg, "engine": "lale"})["time_budget"] == 60, "Lale has no time limit to lift"
    assert external.job_settings({**cfg, "engine_no_limit": False})["time_budget"] == 60
    assert external.budget_label(0) == "No limit"


def test_flaml_without_limit_needs_a_number_of_trials(tmp_path):
    spec = _spec()
    spec.time_budget = None
    with pytest.raises(ValueError, match="maximum number of trials"):
        flaml_engine.train(spec, str(tmp_path))
    cfg = {"engine": "flaml", "task": "classification", "engine_no_limit": True}
    assert "maximum number of trials" in external.problem(cfg)
    assert external.problem({**cfg, "engine_options": {"flaml": {"max_iter": 5}}}) is None


def test_h2o_without_limit_needs_a_number_of_models(tmp_path, monkeypatch):
    from src.engines.external import catalog

    spec = _spec()
    spec.time_budget = None
    with pytest.raises(ValueError, match="maximum number of models"):
        h2o_engine.train(spec, str(tmp_path))
    monkeypatch.setattr(catalog, "unavailable_reason", lambda *_: None)
    cfg = {"engine": "h2o", "task": "classification", "engine_no_limit": True}
    assert "maximum number of models" in external.problem(cfg)
    assert external.problem({**cfg, "engine_options": {"h2o": {"max_models": 5}}}) is None


# ── ONNX files ──────────────────────────────────────────────────────────────────────────
def _onnx_bytes(**options):
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2)).astype("float32")
    model = LogisticRegression().fit(X, X[:, 0] - X[:, 1] > 0)
    rows = options.pop("rows", None)
    shape = [("input", FloatTensorType([rows, 2]))]
    return X, model, to_onnx(model, initial_types=shape, target_opset=17, **options).SerializeToString()


@pytest.mark.parametrize("options", [{}, {"options": {"zipmap": False}}, {"rows": 1}])
def test_onnx_file_predicts_like_its_model(options):
    from src.core.onnx_inference import OnnxTableModel

    X, model, content = _onnx_bytes(**options)
    frame = pd.DataFrame(X, columns=["a", "b"]).assign(note="text")
    onnx_model = OnnxTableModel(content)
    assert onnx_model.width == 2 and onnx_model.default_columns(frame) == []
    answers = onnx_model.predict(frame, ["a", "b"])
    assert answers.iloc[:, 0].astype(bool).tolist() == model.predict(X).tolist()
    assert np.allclose(answers.iloc[:, 1:].to_numpy(dtype=float), model.predict_proba(X), atol=1e-4)
    with pytest.raises(ValueError, match="expects 2 column"):
        onnx_model.predict(frame, ["a"])
    with pytest.raises(ValueError, match="expects numbers"):
        onnx_model.predict(frame, ["a", "note"])


def test_onnx_file_with_one_input_per_column():
    from onnx import TensorProto, helper

    from src.core.onnx_inference import OnnxTableModel

    graph = helper.make_graph(
        [helper.make_node("Add", ["a", "b"], ["total"])], "g",
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, [None, 1]) for n in ("a", "b")],
        [helper.make_tensor_value_info("total", TensorProto.FLOAT, [None, 1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx_model = OnnxTableModel(model.SerializeToString())
    frame = pd.DataFrame({"b": [1, 2], "a": [10, 20]})
    assert onnx_model.predict(frame)["total"].tolist() == [11, 22]
    with pytest.raises(ValueError, match="Missing columns: a"):
        onnx_model.predict(frame[["b"]])


def test_files_that_are_not_table_models_are_refused():
    from src.core.onnx_inference import OnnxTableModel

    with pytest.raises(ValueError, match="not an ONNX model"):
        OnnxTableModel(b"nothing")


def _flaml_model(task, frame, targets, estimator, tmp_path):
    """Train the way a job does and open the saved folder the way a registered model does."""
    from src.engines.external import runner
    from src.engines.external.serving_model import EngineModel

    config = {"engine": "flaml", "task": task, "target": targets, "train_df": frame, "time_budget": 10,
              "engine_options": {"estimators": [estimator]}}
    spec, _, schema = runner.prepare(config, str(tmp_path))
    result = flaml_engine.train(spec, str(tmp_path))
    runner._write_manifest(config, spec, result, schema, str(tmp_path))
    return EngineModel.from_folder(str(tmp_path))


def _numeric_rows():
    frame = _rows(120).drop(columns=["c", "y"]).reset_index(drop=True).astype("float32")
    frame.insert(0, "constant", 1.0)  # FLAML drops it, so the columns it uses are not the first ones
    frame["flag"] = frame["b"] > 1
    return frame


@pytest.mark.parametrize("estimator,labels", [("rf", ["no", "yes"]), ("extra_tree", [10, 20]), ("lrl1", ["no", "yes"]),
                                              ("lrl2", [10, 20])])
def test_flaml_classifier_exported_to_onnx(estimator, labels, tmp_path):
    from src.core.onnx_inference import OnnxTableModel
    from src.engines.external.onnx_export import export_flaml

    frame = _numeric_rows()
    frame["y"] = np.where(frame["b"] > 0, labels[1], labels[0])
    model = _flaml_model("classification", frame, "y", estimator, tmp_path)
    path = export_flaml(model, str(tmp_path / "out"))
    answers = OnnxTableModel(Path(path).read_bytes()).predict(frame)  # columns come from the file
    assert answers.iloc[:, 0].tolist() == list(model.predict(None, frame))
    expected = model.predict(None, frame, {"probabilities": True}).to_numpy()
    assert np.allclose(answers.iloc[:, 1:].to_numpy(dtype=float), expected, atol=1e-3)


def test_flaml_regressors_exported_to_onnx(tmp_path):
    import zipfile

    from src.core.onnx_inference import OnnxTableModel
    from src.engines.external.onnx_export import export_flaml

    frame = _numeric_rows()
    frame["y"], frame["z/1"] = frame["b"] * 2, frame["b"] - 1
    model = _flaml_model("multi_regression", frame, ["y", "z/1"], "rf", tmp_path)
    with zipfile.ZipFile(export_flaml(model, str(tmp_path / "out"))) as archive:
        assert len(archive.namelist()) == 2
        answers = OnnxTableModel(archive.read(archive.namelist()[1])).predict(frame)
    assert np.allclose(answers.iloc[:, 0], model.predict(None, frame)["z/1"], atol=1e-3)


def test_onnx_export_says_what_it_cannot_convert(tmp_path):
    from src.engines.external.onnx_export import export_flaml

    frame = _numeric_rows()
    frame["y"] = (frame["b"] > 0).astype(int)
    with pytest.raises(ValueError, match="lgbm has no ONNX converter"):
        export_flaml(_flaml_model("classification", frame, "y", "lgbm", tmp_path), str(tmp_path / "out"))
    frame["city"] = ["Recife", "Natal"] * 60
    with pytest.raises(ValueError, match="city"):
        export_flaml(_flaml_model("classification", frame, "y", "rf", tmp_path), str(tmp_path / "out"))


def test_onnx_prediction_page(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(APP), default_timeout=90)
    at.session_state["main_nav"] = "📦 Registry & Deploy"
    at.run()
    _, _, content = _onnx_bytes()
    at.file_uploader(key="onnx_model_file").upload("m.onnx", content, "application/octet-stream").run()
    rows = pd.DataFrame({"a": [3.0, -3.0], "b": [0.0, 0.0]})
    at.file_uploader(key="onnx_rows_file").upload("rows.csv", rows.to_csv(index=False).encode(), "text/csv").run()
    at.button(key="onnx_predict").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert at.dataframe[-1].value["onnx_output_label"].astype(int).tolist() == [1, 0]
