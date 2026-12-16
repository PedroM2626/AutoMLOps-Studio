"""Wizard controls for the external AutoML engines (see src/engines/external)."""
import os

from src.engines.external import catalog
from src.ui.common import st

MODEL_SOURCE = "External AutoML engine (AutoGluon, FLAML, H2O, Lale)"

# Score shown for the job, measured on the holdout. First one is the default.
SCORE_METRICS = {
    "classification": ["accuracy", "f1", "precision", "recall", "roc_auc"],
    "regression": ["r2", "rmse", "mae", "mape"],
    "forecast": ["r2", "rmse", "mae", "mape"],
    "ranking": ["ndcg", "rmse", "mae"],
    "multi_label": ["f1_micro", "subset_accuracy", "precision_micro", "recall_micro", "hamming_loss"],
    "multi_task": ["accuracy", "f1", "hamming_loss"],
    "multi_regression": ["r2", "rmse", "mae", "mape"],
    "image_classification": ["accuracy", "f1", "precision", "recall", "roc_auc"],
    "image_multi_label": ["f1_micro", "subset_accuracy", "hamming_loss"],
}


def is_external(cfg: dict) -> bool:
    return cfg.get("model_source") == MODEL_SOURCE


def problem(cfg: dict) -> str | None:
    """What still keeps this configuration from being submitted, in words for the user."""
    engine, task, data_type = cfg.get("engine"), cfg.get("task", "classification"), cfg.get("data_type", "tabular")
    if cfg.get("semi_supervised"):
        return "External engines do not train on partly labeled data. Choose the Supervised paradigm."
    if engine not in catalog.ENGINES or not catalog.supports(engine, task, data_type):
        return "Choose an engine that supports this task and data type."
    reason = catalog.unavailable_reason(engine, task, data_type)
    if reason:
        return f"{catalog.label(engine)} cannot run here: {reason}."
    if task == "forecast" and not cfg.get("date_col"):
        return "Choose the date column."
    if task == "ranking" and not cfg.get("group_col"):
        return "Choose the column that identifies each query."
    if data_type == catalog.TEXT and not cfg.get("selected_nlp_cols"):
        return "Choose at least one text column."
    if engine == "h2o":
        from src.engines.external.h2o_engine import BASE_ALGORITHMS
        if set(BASE_ALGORITHMS) <= set(_chosen_options(cfg).get("exclude_algos", [])):
            return "Keep at least one H2O algorithm besides StackedEnsemble."
        if cfg.get("engine_no_limit") and not _chosen_options(cfg).get("max_models"):
            return "Without a time limit, set the maximum number of models in the H2O settings."
    if engine == "flaml" and cfg.get("engine_no_limit") and not _chosen_options(cfg).get("max_iter"):
        return "Without a time limit, set the maximum number of trials in the FLAML settings."
    if data_type == catalog.MULTIMODAL:
        if not (cfg.get("selected_nlp_cols") or cfg.get("image_columns")):
            return "Choose at least one text or image column."
        if cfg.get("image_columns") and not cfg.get("image_archive"):
            return "Choose the ZIP dataset with the images."
    return None


def is_ready(cfg: dict) -> bool:
    return problem(cfg) is None


def _columns(cfg: dict) -> list[str]:
    """Feature columns kept in the schema editor of step 1."""
    target = cfg.get("target")
    targets = target if isinstance(target, list) else [target]
    return [row["Column Name"] for row in cfg.get("schema_overrides") or []
            if row.get("Include", True) and row["Column Name"] not in targets]


def _select_column(label, options, current, key, **kwargs):
    index = options.index(current) if current in options else None
    return st.selectbox(label, options, index=index, key=key, placeholder="Choose a column", **kwargs)


def _archive_picker(cfg: dict, get_datasets, get_versions, base_path) -> None:
    options = [""] + list(get_datasets())
    current = cfg.get("image_dataset")
    name = st.selectbox("Image archive (ZIP dataset)", options, key="wiz_ext_zip",
                        index=options.index(current) if current in options else 0,
                        help="The image column must name files of this archive (PNG or JPEG).")
    cfg["image_dataset"], cfg["image_archive"] = name, None
    if not name:
        return
    version = st.selectbox("Version (ZIP)", get_versions(name), key="wiz_ext_zip_ver")
    if version and version.lower().endswith(".zip"):
        cfg["image_archive"] = os.path.join(base_path, name, version)
    elif version:
        st.error("The image archive must be a ZIP dataset.")


def _engine_radio(task: str, data_type: str, current):
    usable, blocked = catalog.engines_for(task, data_type)
    for engine, reason in blocked.items():
        st.caption(f"{catalog.label(engine)}: {reason}.")
    if not usable:
        return None
    return st.radio("Engine", usable, index=usable.index(current) if current in usable else 0,
                    format_func=catalog.label, horizontal=True, key="wiz_ext_engine",
                    captions=[catalog.ENGINES[engine].summary for engine in usable])


_NO_LIMIT = {
    "autogluon": "AutoGluon trains every model of the preset to the end. It can take hours; the job can be cancelled.",
    "flaml": "FLAML searches until it reaches the maximum number of trials, which becomes required.",
    "h2o": "H2O trains until it reaches the maximum number of models, which becomes required.",
}


def time_budget(cfg: dict) -> int:
    """Seconds for the job; 0 means no limit. Lale never has one: it tries a fixed number of pipelines."""
    if cfg.get("engine_no_limit") and cfg.get("engine") != "lale":
        return 0
    return int(cfg.get("engine_time_budget") or 120)


def budget_label(seconds) -> str:
    return f"{seconds} s" if seconds else "No limit"


def _budget_and_metric(engine: str, task: str, cfg: dict, prefix: str) -> None:
    left, middle, right = st.columns(3)
    with left:
        unlimited = bool(cfg.get("engine_no_limit")) and engine != "lale"
        cfg["engine_time_budget"] = int(st.number_input(
            "Time budget (s)", 30, 86400, int(cfg.get("engine_time_budget") or 120), step=30, key=f"{prefix}_budget",
            disabled=unlimited,
            help="Training time for the whole job. Loading data, saving and scoring come on top. "
                 "With several targets it is split between them."))
        if engine != "lale":
            # The field above is drawn first, so it reads the choice of the previous run.
            cfg["engine_no_limit"] = st.checkbox("No time limit", unlimited, key=f"{prefix}_no_limit",
                                                 help=_NO_LIMIT[engine])
            if cfg["engine_no_limit"] != unlimited:
                st.rerun()
    with middle:
        metrics = SCORE_METRICS[task]
        current = cfg.get("optimization_metric")
        cfg["optimization_metric"] = st.selectbox(
            "Score metric", metrics, index=metrics.index(current) if current in metrics else 0, key=f"{prefix}_metric",
            help="Measured on the holdout rows. The engine searches with the closest metric it has; "
                 "the leaderboard of the job names the one it used.")
    with right:
        if engine == "autogluon":
            from src.engines.external.autogluon_engine import PRESETS
            current = cfg.get("engine_preset")
            cfg["engine_preset"] = st.selectbox(
                "Quality preset", PRESETS, index=PRESETS.index(current) if current in PRESETS else 0,
                key=f"{prefix}_preset", help="Better presets stack more models: slower to train and to predict.")
    if engine == "lale":
        st.caption("Lale has no usable time limit: the budget sets the number of pipelines it tries "
                   "(5, or 10 from 300 s up), so a large dataset can take longer than the budget.")


def _engine_options(engine: str, task: str, cfg: dict) -> None:
    """Optional settings of one engine, kept apart per engine so switching loses nothing."""
    options = cfg.setdefault("engine_options", {}).setdefault(engine, {})
    if engine == "flaml":
        from src.engines.external.flaml_engine import estimators_for
        choices = estimators_for(task)
        with st.expander("🔧 FLAML settings (optional)"):
            options["estimators"] = st.multiselect(
                "Estimators", choices, default=[e for e in options.get("estimators") or [] if e in choices],
                key=f"wiz_ext_flaml_estimators_{task}", placeholder="Automatic",
                help="Learners the search may use. Empty leaves the choice to FLAML.")
            options["max_iter"] = int(st.number_input(
                "Maximum number of trials", 0, 100000, int(options.get("max_iter") or 0), key="wiz_ext_flaml_trials",
                help="0 means no maximum. The search stops at this number or at the time budget, "
                     "whichever comes first. With several targets it applies to each one."))
    elif engine == "h2o":
        from src.engines.external.h2o_engine import ALGORITHMS
        with st.expander("🔧 H2O settings (optional)"):
            options["max_models"] = int(st.number_input(
                "Maximum number of models", 0, 500, int(options.get("max_models") or 0), key="wiz_ext_h2o_models",
                help="0 means no maximum. The search stops at this number or at the time budget, "
                     "whichever comes first. Ensembles are not counted. With several targets it applies to each one."))
            options["exclude_algos"] = st.multiselect(
                "Excluded algorithms", ALGORITHMS, default=options.get("exclude_algos") or [],
                key="wiz_ext_h2o_exclude", placeholder="None")
            if task in catalog.CLASSIFICATION_TASKS:
                options["balance_classes"] = st.checkbox(
                    "Balance classes", bool(options.get("balance_classes")), key="wiz_ext_h2o_balance",
                    help="Resamples the rows so every class weighs the same. Useful when one class is rare. "
                         "It changes the predicted probabilities.")


def render_engine_settings(cfg: dict, get_datasets, get_versions, base_path) -> None:
    """Step 3 of the wizard when the model source is an external engine."""
    task, data_type = cfg.get("task", "classification"), cfg.get("data_type", "tabular")
    if cfg.get("semi_supervised"):
        st.warning(problem(cfg))
        return
    engine = cfg["engine"] = _engine_radio(task, data_type, cfg.get("engine"))
    if engine is None:
        st.warning(f"No external engine available here trains {task.replace('_', ' ')} on {data_type} data. "
                   "Go back and change the task or the data type, or use Standard AutoML.")
        return

    columns = _columns(cfg)
    if task == "forecast":
        st.info("FLAML forecasts the whole holdout period from the training period alone. Standard AutoML "
                "predicts one step at a time from the real previous values, which is an easier problem, so "
                "compare the two scores with that in mind.")
        cfg["date_col"] = _select_column("Date column", columns, cfg.get("date_col"), "wiz_ext_date")
        cfg["forecast_horizon"] = int(st.number_input(
            "Forecast horizon (rows)", 1, 10000, int(cfg.get("forecast_horizon") or 1), key="wiz_ext_horizon",
            help="Length of each validation window during the search."))
    if task == "ranking":
        cfg["group_col"] = _select_column("Query column", columns, cfg.get("group_col"), "wiz_ext_group",
                                          help="Rows with the same value are ranked against each other.")
    if data_type in (catalog.TEXT, catalog.MULTIMODAL):
        cfg["selected_nlp_cols"] = st.multiselect(
            "Text columns", columns, default=[c for c in cfg.get("selected_nlp_cols") or [] if c in columns],
            key="wiz_ext_text")
        st.caption("The first run downloads a pretrained model from Hugging Face. Without a GPU, training is slow.")
    if data_type == catalog.MULTIMODAL:
        options = [c for c in columns if c not in cfg["selected_nlp_cols"]]
        cfg["image_columns"] = st.multiselect(
            "Image columns", options, default=[c for c in cfg.get("image_columns") or [] if c in options],
            key="wiz_ext_image")
        if cfg["image_columns"]:
            _archive_picker(cfg, get_datasets, get_versions, base_path)

    _budget_and_metric(engine, task, cfg, "wiz_ext")
    if data_type == catalog.TABULAR and task != "ranking":
        cfg["engine_folds"] = int(st.number_input(
            "Internal validation folds", 0, 20, int(cfg.get("engine_folds") or 0), key="wiz_ext_folds",
            help="0 or 1 leaves validation to the engine."))
    _engine_options(engine, task, cfg)
    missing = problem(cfg)
    if missing:
        st.warning(missing)


def _chosen_options(cfg: dict) -> dict:
    """Settings of the chosen engine that differ from its defaults."""
    options = (cfg.get("engine_options") or {}).get(cfg["engine"]) or {}
    return {name: value for name, value in options.items() if value}


def render_summary(cfg: dict) -> None:
    rows = [("📊 Dataset(s)", ", ".join(cfg.get("ds_list", ["-"]))),
            ("🎯 Task", cfg.get("task", "classification").replace("_", " ").title()),
            ("🤖 Engine", catalog.label(cfg["engine"])),
            ("⏱️ Time budget", budget_label(time_budget(cfg))),
            ("📈 Score metric", cfg.get("optimization_metric", "").upper())]
    if cfg["engine"] == "autogluon":
        rows.append(("🏃 Quality preset", cfg.get("engine_preset", "medium_quality")))
    names = {"estimators": "Estimators", "max_iter": "Maximum of trials", "max_models": "Maximum of models", "exclude_algos": "Excluded algorithms",
             "balance_classes": "Balance classes"}
    for key, value in _chosen_options(cfg).items():
        rows.append((f"🔧 {names[key]}", ", ".join(value) if isinstance(value, list) else
                     "Yes" if value is True else value))
    st.markdown("<div class='summary-card'>" + "".join(
        f"<div class='summary-row'><span class='summary-key'>{name}</span><span class='summary-val'>{value}</span></div>"
        for name, value in rows) + "</div>", unsafe_allow_html=True)


def job_settings(cfg: dict) -> dict:
    """What an external job changes in the configuration every wizard job carries."""
    folds = int(cfg.get("engine_folds") or 0) if cfg.get("data_type", "tabular") == catalog.TABULAR else 0
    multimodal = cfg.get("data_type") == catalog.MULTIMODAL
    return {
        "type": "external",
        "engine": cfg["engine"],
        "time_budget": time_budget(cfg),
        "engine_preset": cfg.get("engine_preset", "medium_quality"),
        "engine_options": _chosen_options(cfg),
        "validation_strategy": "cv" if folds > 1 else "auto",
        "validation_params": {"folds": folds} if folds > 1 else {},
        "group_col": cfg.get("group_col") if cfg.get("task") == "ranking" else None,
        "image_columns": cfg.get("image_columns") if multimodal else [],
        "image_archive": cfg.get("image_archive") if multimodal else None,
        "selected_models": None,
        "custom_models": {},
    }


def render_vision_engine(task: str) -> str:
    """Engine choice of the Vision Studio; tasks no external engine trains show nothing."""
    usable, blocked = catalog.engines_for(task)
    for engine, reason in blocked.items():
        st.caption(f"{catalog.label(engine)}: {reason}.")
    if not usable:
        return catalog.STUDIO_ENGINE
    return st.radio(
        "Training engine", [catalog.STUDIO_ENGINE, *usable], horizontal=True, key="cv_engine",
        format_func=lambda key: "Studio (PyTorch backbones)" if key == catalog.STUDIO_ENGINE else catalog.label(key))


def render_vision_settings(task: str, engine: str, archive, label_csv, tracking_uri: str) -> None:
    """Settings and submit button of an external image job, which runs as a background job."""
    cfg = st.session_state.setdefault("cv_external_config", {})
    _budget_and_metric(engine, task, cfg, f"cv_ext_{task}")
    test_size = st.slider("Holdout (%)", 5, 50, 20, key="cv_ext_holdout",
                          help="Images kept out of training and used to score the model.") / 100
    st.caption("The first run downloads a pretrained model from Hugging Face. Without a GPU, training is slow.")
    name = st.text_input("Experiment Name", value=f"{engine}_{task}", key="cv_ext_name")
    if not st.button("🚀 Submit Experiment", type="primary", key="cv_ext_submit"):
        return
    if not archive or not str(archive).lower().endswith(".zip"):
        st.error("Choose an image dataset in ZIP format.")
        return
    if task == "image_multi_label" and not label_csv:
        st.error("Choose the CSV dataset with the labels.")
        return
    clean = "".join(c for c in name if ord(c) < 128).strip() or f"{engine}_{task}"
    job_id = st.session_state["job_manager"].submit_job({
        "type": "external", "engine": engine, "task": task, "data_type": catalog.IMAGE,
        "image_archive": archive, "label_csv": label_csv, "test_size": test_size,
        "time_budget": time_budget(cfg), "engine_preset": cfg.get("engine_preset"),
        "optimization_metric": cfg["optimization_metric"], "experiment_name": clean,
        "random_state": 42, "mlflow_tracking_uri": tracking_uri,
        "dagshub_user": os.environ.get("MLFLOW_TRACKING_USERNAME"),
        "dagshub_token": os.environ.get("MLFLOW_TRACKING_PASSWORD"),
    }, name=clean)
    st.success(f"✅ Experiment **{clean}** submitted! (ID: `{job_id}`)")
    st.info("📊 View live progress in the **Experiments** tab.")


def comparison_tables(jobs) -> dict:
    """{title: table} for every holdout that two or more finished jobs were scored on."""
    import pandas as pd

    from src.engines.metrics import LOWER_IS_BETTER

    groups = {}
    for job in jobs:
        if job.holdout_id and job.config.get("eval_metrics"):
            groups.setdefault((job.holdout_id, job.config.get("task")), []).append(job)
    tables = {}
    for (holdout_id, task), members in groups.items():
        if len(members) < 2:
            continue
        table = pd.DataFrame([{
            "Experiment": job.name, "Engine": catalog.label(job.engine),
            "Best model": (job.config.get("best_params") or {}).get("model_name", "?"),
            "Duration": job.duration_str,
            **{name: value for name, value in job.config["eval_metrics"].items()
               if isinstance(value, (int, float)) and name != "n_outputs"},
        } for job in members])
        metric = next((m for m in SCORE_METRICS.get(task, []) if m in table.columns), None)
        if metric:
            table = table.sort_values(metric, ascending=metric in LOWER_IS_BETTER, ignore_index=True)
        target = members[0].config.get("target")
        target = ", ".join(target) if isinstance(target, list) else target
        tables[f"{str(task).replace('_', ' ').title()} · {target} · {holdout_id}"] = table
    return tables


def offer_flaml_onnx(uri, folder_name):
    """Convert a FLAML model and show its download button."""
    import mlflow

    from src.engines.external.onnx_export import export_flaml

    model = mlflow.pyfunc.load_model(uri).unwrap_python_model()
    path = export_flaml(model, os.path.join(os.getcwd(), "tmp", "exports", folder_name))
    with open(path, "rb") as handle:
        st.download_button("📥 Click to Download ONNX", handle, file_name=os.path.basename(path))
    st.success("Model converted to ONNX!")
