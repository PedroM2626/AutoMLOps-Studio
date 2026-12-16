"""ONNX files from FLAML models, the only external engine whose models can be converted here."""
from __future__ import annotations

import copy
import json
import os
import re
import zipfile

import numpy as np

# Learners skl2onnx converts. LightGBM, XGBoost and CatBoost are not scikit-learn models, and a
# converted kneighbor answers differently from the original for rows it was trained on.
CONVERTIBLE = ("rf", "extra_tree", "lrl1", "lrl2")


def _with_labels(automl):
    """The scikit-learn model FLAML trained, answering with the original class labels."""
    estimator = copy.copy(automl.model.estimator)
    encoder = getattr(automl, "_label_transformer", None)
    if encoder is not None:
        labels = np.asarray(encoder.classes_)
        estimator.classes_ = labels.astype("int64") if labels.dtype.kind in "iu" else labels.astype(str)
    return estimator


def _pipeline(automl, features: list[str]):
    """Column selection and gap filling as FLAML learned them, followed by the model."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    fitted = automl._transformer
    positions = [features.index(name) for name in fitted._num_columns]
    medians = fitted.transformer.named_transformers_["continuous"].statistics_
    row = np.zeros((1, len(features)))
    row[:, positions] = medians  # the median of one row is the row, so this fit restores FLAML's
    prepare = ColumnTransformer([("numbers", SimpleImputer(strategy="median"), positions)]).fit(row)
    return Pipeline([("prepare", prepare), ("model", _with_labels(automl))])


def export_flaml(model, folder: str) -> str:
    """Write an .onnx file (a .zip with one per target when there are several); returns its path.

    `model` is the EngineModel of the run. The file takes one float tensor with the columns
    named in its `feature_names` metadata, in that order; NaN marks a gap.
    """
    from onnx.helper import set_model_props
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType

    if model.engine != "flaml":
        raise ValueError("Only FLAML models can be exported to ONNX. Use the API bundle for the other engines.")
    if model.manifest["task"] in ("forecast", "ranking"):
        raise ValueError("ONNX export does not cover forecasting or ranking models.")
    other = [column["name"] for column in model.manifest["features"] if column["kind"] in ("string", "datetime")]
    if other:
        raise ValueError(f"ONNX export only covers numeric columns, and this model uses: {', '.join(other)}.")
    learners = {target: automl.best_estimator for target, automl in model.models.items()}
    blocked = sorted(set(learners.values()) - set(CONVERTIBLE))
    if blocked:
        raise ValueError(f"The learner {', '.join(blocked)} has no ONNX converter. Train again choosing among "
                         f"{', '.join(CONVERTIBLE)} in the FLAML settings.")

    features = [column["name"] for column in model.manifest["features"]]
    os.makedirs(folder, exist_ok=True)
    paths = []
    for index, (target, automl) in enumerate(model.models.items()):
        pipeline = _pipeline(automl, features)
        options = {id(pipeline): {"zipmap": False}} if target in model.classes else None
        converted = to_onnx(pipeline, initial_types=[("input", FloatTensorType([None, len(features)]))],
                            options=options, target_opset=17)
        set_model_props(converted, {"feature_names": json.dumps(features), "target": target})
        path = os.path.join(folder, f"{index}_{re.sub(r'[^A-Za-z0-9_-]', '_', target)}.onnx")
        with open(path, "wb") as handle:
            handle.write(converted.SerializeToString())
        paths.append(path)
    if len(paths) == 1:
        return paths[0]
    archive = os.path.join(folder, "models_onnx.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            bundle.write(path, os.path.basename(path))
    return archive
