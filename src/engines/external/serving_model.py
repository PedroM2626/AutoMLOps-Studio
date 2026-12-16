"""The MLflow model written for every external engine.

This file is logged as the model's own code ("models from code"), so it runs outside the
Studio: inside an exported API bundle there is no `src` package. Keep its imports to the
standard library, pandas, numpy and mlflow, and import the engines lazily.

A model is a folder (`engine_model`) holding the engine's files and engine.json, which says
which engine wrote them, the columns and types it was trained on, and the class labels.
"""
import base64
import binascii
import json
import os
import pickle
import socket
import tempfile
import threading

import mlflow
import numpy as np
import pandas as pd

MANIFEST = "engine.json"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def column_kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_numeric_dtype(series):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "string"


def apply_schema(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Select the training columns, in order, with the training types.

    Used on the training rows as well, so the engine sees the same types when it predicts.
    """
    missing = [column["name"] for column in columns if column["name"] not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(map(str, missing))}")
    result = {}
    for column in columns:
        values, kind = frame[column["name"]], column["kind"]
        if kind in ("integer", "number", "boolean"):
            if values.dtype == object:
                values = values.map(lambda v: {"true": 1, "false": 0}.get(str(v).strip().lower(), v))
            numeric = pd.to_numeric(values, errors="raise").astype("float64")
            whole = not numeric.isna().any()
            if kind == "boolean" and whole:
                numeric = numeric.astype(bool)
            elif kind == "integer" and whole and (numeric == numeric.round()).all():
                numeric = numeric.astype("int64")
            result[column["name"]] = numeric
        elif kind == "datetime":
            result[column["name"]] = pd.to_datetime(values)
        else:
            result[column["name"]] = values.astype(object).map(str).where(values.notna(), np.nan)
    return pd.DataFrame(result, index=frame.index)


def h2o_frame_values(frame: pd.DataFrame) -> pd.DataFrame:
    """H2O reads a CSV: booleans and dates go as 0/1 and epoch seconds, text stays text."""
    values = frame.copy()
    for name in values.columns:
        if pd.api.types.is_bool_dtype(values[name]):
            values[name] = values[name].astype("int64")
        elif pd.api.types.is_datetime64_any_dtype(values[name]):
            values[name] = (values[name] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    return values


def h2o_table(values: pd.DataFrame, types=None):
    """An H2OFrame with declared column types: H2O's own guess depends on the rows it gets."""
    import h2o

    types = {
        **{name: "real" if pd.api.types.is_numeric_dtype(values[name]) else "enum" for name in values.columns},
        **(types or {}),
    }
    return h2o.H2OFrame(values, column_types=types)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# h2o keeps one connection per process, shared by every H2O model loaded in it.
_H2O_LOCK = threading.RLock()


class _ImageFiles:
    """Give the engine files on disk: image cells may hold a path or a base64-encoded image,
    which is the only form a remote API caller can send."""

    def __init__(self, columns):
        self.columns = columns
        self.folder = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.folder is not None:
            self.folder.cleanup()

    def _path(self, value, index):
        text = "" if value is None else str(value)
        if len(text) < 1024 and text.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(text):
            return text
        payload = text.split(",", 1)[1] if text.startswith("data:image") else text
        try:
            content = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            content = b""
        # Only the formats the engines are trained on are accepted; the rest is refused here
        # instead of being handed to an image decoder.
        suffix = ".png" if content.startswith(b"\x89PNG") else ".jpg" if content.startswith(b"\xff\xd8") else None
        if suffix is None:
            raise ValueError("An image value must be the path of a PNG or JPEG file, or one encoded in base64.")
        if self.folder is None:
            self.folder = tempfile.TemporaryDirectory(prefix="engine_images_")
        path = os.path.join(self.folder.name, f"{index}{suffix}")
        with open(path, "wb") as handle:
            handle.write(content)
        return path

    def resolve(self, frame):
        frame = frame.copy()
        for number, name in enumerate(self.columns):
            frame[name] = [self._path(value, f"{number}_{row}") for row, value in enumerate(frame[name])]
        return frame


class EngineModel(mlflow.pyfunc.PythonModel):
    """predict(rows) -> one value per row, or a DataFrame with one column per target.

    With params={"probabilities": True} a classifier returns a DataFrame of class
    probabilities instead.
    """

    @classmethod
    def from_folder(cls, folder):
        model = cls()
        model._open(folder)
        return model

    def load_context(self, context):
        self._open(context.artifacts["engine_model"])

    def _open(self, folder):
        self.folder = str(folder)
        with open(os.path.join(self.folder, MANIFEST), encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        self.engine = self.manifest["engine"]
        self.targets = self.manifest["targets"]
        self.classes = self.manifest.get("classes") or {}
        getattr(self, f"_load_{self.engine}")()

    # -- loading -------------------------------------------------------------------------
    def _load_autogluon(self):
        if self.manifest["kind"] == "tabular":
            from autogluon.tabular import TabularPredictor as Predictor
        else:
            from autogluon.multimodal import MultiModalPredictor as Predictor
        self.models = {target: Predictor.load(os.path.join(self.folder, name))
                       for target, name in self.manifest["folders"].items()}

    def _load_flaml(self):
        self.models = {}
        for target, name in self.manifest["files"].items():
            with open(os.path.join(self.folder, name), "rb") as handle:
                self.models[target] = pickle.load(handle)

    def _load_lale(self):
        import joblib

        self.models = {target: joblib.load(os.path.join(self.folder, name))
                       for target, name in self.manifest["files"].items()}

    def _load_h2o(self):
        # The open-source edition predicts inside a cluster, so loading a model starts a small
        # local one (Java needed). It stays up until close() or the end of the process.
        with _H2O_LOCK:
            h2o = self._h2o_cluster()
            self.models = {target: h2o.load_model(os.path.join(self.folder, name))
                           for target, name in self.manifest["files"].items()}

    def _h2o_cluster(self):
        import h2o

        connection = h2o.connection()
        if connection is None or not connection.connected or not h2o.cluster().is_running():
            h2o.init(ip="127.0.0.1", port=free_port(), nthreads=-1,
                     max_mem_size=os.environ.get("H2O_SERVING_MEMORY", "1G"))
        h2o.no_progress()
        return h2o

    def close(self):
        """Stop the H2O cluster, if this model uses one. Nothing to do for the other engines."""
        if self.engine == "h2o":
            import h2o

            with _H2O_LOCK:
                h2o.cluster().shutdown(prompt=False)

    # -- scoring -------------------------------------------------------------------------
    def _score_h2o(self, target, frame):
        import h2o

        with _H2O_LOCK:
            rows = h2o_table(h2o_frame_values(frame))
            scored = self.models[target].predict(rows)
            result = scored.as_data_frame()
            h2o.remove([rows, scored])
        return result.assign(predict=result["predict"].astype(str)) if self.classes else result

    def _labels(self, target, values):
        """Class labels with their training type: some engines hand them back as text."""
        known = {str(label): label for label in self.classes[target]}
        return np.array([known.get(str(value), value) for value in values], dtype=object
                        if any(isinstance(label, str) for label in known.values()) else None)

    def _predict_target(self, target, frame):
        model = self.models[target]
        if self.engine == "h2o":
            values = self._score_h2o(target, frame)["predict"]
            values = values if target in self.classes else values.astype(float)
        elif self.engine == "lale":
            values = model["model"].predict(model["encoder"].transform(frame))
            if model["label_encoder"] is not None:
                values = model["label_encoder"].inverse_transform(np.asarray(values).astype(int))
        else:
            values = model.predict(frame)
        values = np.asarray(values).ravel()
        return self._labels(target, values) if target in self.classes else values.astype(float)

    def _probabilities_target(self, target, frame):
        labels = self.classes[target]
        model = self.models[target]
        if self.engine == "h2o":
            scored = self._score_h2o(target, frame).drop(columns=["predict"])
            by_label = {str(label): column for label, column in zip(sorted(map(str, labels)), scored.columns)}
            return pd.DataFrame({label: scored[by_label[str(label)]].to_numpy() for label in labels})
        if self.engine == "lale":
            values = model["model"].predict_proba(model["encoder"].transform(frame))
            order = list(model["label_encoder"].classes_)
        elif self.engine == "flaml":
            values, order = model.predict_proba(frame), list(model.classes_)
        else:
            scored = model.predict_proba(frame)
            values, order = np.asarray(scored), list(scored.columns)
        column = {str(label): position for position, label in enumerate(order)}
        values = np.asarray(values)
        return pd.DataFrame({label: values[:, column[str(label)]] for label in labels})

    def predict(self, context, model_input, params=None):
        frame = model_input if isinstance(model_input, pd.DataFrame) else pd.DataFrame(model_input)
        frame = apply_schema(frame, self.manifest["features"]).reset_index(drop=True)
        with _ImageFiles(self.manifest.get("image_columns") or []) as images:
            frame = images.resolve(frame)
            if params and params.get("probabilities"):
                if not self.classes:
                    raise ValueError("This model predicts numbers, so it has no class probabilities.")
                tables = {target: self._probabilities_target(target, frame) for target in self.targets}
                if len(self.targets) == 1:
                    return tables[self.targets[0]]
                return pd.concat([table.add_prefix(f"{target}=") for target, table in tables.items()], axis=1)
            predictions = {target: self._predict_target(target, frame) for target in self.targets}
        if len(self.targets) == 1:
            return predictions[self.targets[0]]
        return pd.DataFrame(predictions)


mlflow.models.set_model(EngineModel())
