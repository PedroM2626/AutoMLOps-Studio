"""Predict table rows with an ONNX file, from this app or from anywhere else."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

_TYPES = {
    "tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(float16)": np.float16,
    "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_, "tensor(string)": object,
}


class OnnxTableModel:
    def __init__(self, content: bytes):
        import onnxruntime

        try:
            self.session = onnxruntime.InferenceSession(content, providers=["CPUExecutionProvider"])
        except Exception as error:
            raise ValueError(f"This file is not an ONNX model that can run here: {error}") from error
        self.inputs = self.session.get_inputs()
        unsupported = [f"{i.name} {i.type} {i.shape}" for i in self.inputs if i.type not in _TYPES or len(i.shape) > 2]
        if unsupported:
            raise ValueError("Only models that read table rows are supported. Inputs found: " + "; ".join(unsupported))
        # One matrix holding every column, or one input per column.
        self.matrix = len(self.inputs) == 1
        stored = self.session.get_modelmeta().custom_metadata_map.get("feature_names")
        self.features = json.loads(stored) if stored else [] if self.matrix else [i.name for i in self.inputs]

    @property
    def width(self) -> int | None:
        """Columns the matrix input expects, when the file says it."""
        shape = self.inputs[0].shape
        size = shape[1] if self.matrix and len(shape) == 2 else 1 if self.matrix else len(self.inputs)
        return size if isinstance(size, int) else None

    def default_columns(self, frame: pd.DataFrame) -> list[str]:
        """Columns to read: the names in the file, or every column when their number fits."""
        if self.features:
            return [name for name in self.features if name in frame.columns]
        return list(frame.columns) if self.width in (None, len(frame.columns)) else []

    def _feeds(self, frame: pd.DataFrame, columns: list[str]) -> dict:
        if self.matrix:
            if self.width is not None and len(columns) != self.width:
                raise ValueError(f"The model expects {self.width} column(s) and {len(columns)} were chosen.")
            spec = self.inputs[0]
            values = self._cast(frame[columns], spec)
            return {spec.name: values.ravel() if len(spec.shape) == 1 else values}
        missing = [i.name for i in self.inputs if i.name not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        return {i.name: self._cast(frame[[i.name]], i).reshape((-1, 1) if len(i.shape) == 2 else (-1,))
                for i in self.inputs}

    @staticmethod
    def _cast(values: pd.DataFrame, spec) -> np.ndarray:
        kind = _TYPES[spec.type]
        if kind is object:
            return values.astype(str).to_numpy(dtype=object)
        try:
            numbers = values.apply(pd.to_numeric).to_numpy(dtype="float64", na_value=np.nan)
        except (ValueError, TypeError) as error:
            raise ValueError(f"The model expects numbers: {error}") from error
        if np.issubdtype(kind, np.floating):
            return numbers.astype(kind)
        if np.isnan(numbers).any():
            raise ValueError("The model expects whole numbers, and there are empty cells.")
        return numbers.astype(kind)

    def predict(self, frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        """One row per input row and one column per value the model answers."""
        feeds = self._feeds(frame, columns if columns is not None else self.default_columns(frame))
        names = [output.name for output in self.session.get_outputs()]
        if self.inputs[0].shape and self.inputs[0].shape[0] == 1 and len(frame) > 1:
            # Exported for a single row: ask once per row.
            runs = [self.session.run(None, {k: v[i:i + 1] for k, v in feeds.items()}) for i in range(len(frame))]
            outputs = [sum((list(run[i]) for run in runs), []) for i in range(len(names))]
        else:
            outputs = self.session.run(None, feeds)
        result = {}
        for name, values in zip(names, outputs):
            if len(values) and isinstance(values[0], dict):  # scikit-learn's default probability output
                for label in values[0]:
                    result[f"{name}_{label}"] = [row[label] for row in values]
                continue
            values = np.asarray(values)
            if len(values) != len(frame):
                raise ValueError(f"The output '{name}' has {len(values)} rows for {len(frame)} input rows.")
            values = values.reshape(len(frame), -1)
            for position in range(values.shape[1]):
                result[name if values.shape[1] == 1 else f"{name}_{position}"] = values[:, position]
        return pd.DataFrame(result, index=frame.index)
