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
