"""Which external engine can train which task, and whether it is usable in this interpreter.

The app offers only the rows below whose packages are installed, so a light install
(requirements-lite.txt) keeps working and simply shows fewer engines.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from dataclasses import dataclass, field

STUDIO_ENGINE = "studio"

TABULAR = "tabular"
SEQUENTIAL = "sequential"
TEXT = "text"
MULTIMODAL = "multimodal"
IMAGE = "image"

# Tasks whose target is a list of columns: the engine trains one predictor per column.
MULTI_TARGET_TASKS = ("multi_label", "multi_task", "multi_regression", "image_multi_label")
CLASSIFICATION_TASKS = ("classification", "multi_label", "multi_task", "image_classification", "image_multi_label")
IMAGE_TASKS = ("image_classification", "image_multi_label")


@dataclass(frozen=True)
class Engine:
    key: str
    label: str
    summary: str
    # (data type, task) -> module that has to be importable for that row
    rows: dict = field(default_factory=dict)
    needs_java: bool = False


ENGINES = {
    "autogluon": Engine(
        "autogluon", "AutoGluon",
        "Stacks and ensembles many model families; also covers text, images and mixed columns.",
        {
            **{(TABULAR, task): "autogluon.tabular"
               for task in ("classification", "regression", "multi_label", "multi_task", "multi_regression")},
            **{(kind, task): "autogluon.multimodal"
               for kind in (TEXT, MULTIMODAL) for task in ("classification", "regression")},
            **{(IMAGE, task): "autogluon.multimodal" for task in IMAGE_TASKS},
        },
    ),
    "flaml": Engine(
        "flaml", "FLAML",
        "Light, budget-driven search over boosted trees; also native forecasting and ranking.",
        {
            **{(TABULAR, task): "flaml"
               for task in ("classification", "regression", "ranking",
                            "multi_label", "multi_task", "multi_regression")},
            (SEQUENTIAL, "forecast"): "flaml",
        },
    ),
    "h2o": Engine(
        "h2o", "H2O AutoML",
        "Trains and stacks models on a local Java cluster. Needs a Java runtime.",
        {(TABULAR, task): "h2o"
         for task in ("classification", "regression", "multi_label", "multi_task", "multi_regression")},
        needs_java=True,
    ),
    "lale": Engine(
        "lale", "Lale",
        "Searches a small scikit-learn pipeline (scaler or PCA, then a linear model or a forest).",
        {(TABULAR, task): "lale"
         for task in ("classification", "regression", "multi_label", "multi_task", "multi_regression")},
    ),
}


def normalise_data_type(task: str, data_type: str | None) -> str:
    """The data type an engine row is keyed on, from the wizard's own values."""
    if task in IMAGE_TASKS:
        return IMAGE
    if task == "forecast":
        return SEQUENTIAL
    return data_type or TABULAR


def supports(engine: str, task: str, data_type: str | None = None) -> bool:
    return (normalise_data_type(task, data_type), task) in ENGINES[engine].rows


def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def java_available() -> bool:
    if shutil.which("java"):
        return True
    home = os.environ.get("JAVA_HOME")
    return bool(home) and any(os.path.isfile(os.path.join(home, "bin", name)) for name in ("java", "java.exe"))


def unavailable_reason(engine: str, task: str, data_type: str | None = None) -> str | None:
    """Why a supported row cannot run here, or None when it can."""
    info = ENGINES[engine]
    module = info.rows[(normalise_data_type(task, data_type), task)]
    if not _importable(module):
        return f"not installed (pip install \"automlops-studio[{engine}]\" or {module})"
    if info.needs_java and not java_available():
        return "needs a Java runtime (java was not found on PATH or in JAVA_HOME)"
    return None


def engines_for(task: str, data_type: str | None = None) -> tuple[list[str], dict[str, str]]:
    """(usable engine keys, {unusable engine key: reason}) for one task, in catalog order."""
    usable, blocked = [], {}
    for key in ENGINES:
        if not supports(key, task, data_type):
            continue
        reason = unavailable_reason(key, task, data_type)
        if reason is None:
            usable.append(key)
        else:
            blocked[key] = reason
    return usable, blocked


def label(engine: str) -> str:
    return "Studio (Optuna)" if engine == STUDIO_ENGINE else ENGINES[engine].label
