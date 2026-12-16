# Changelog

All notable changes are listed here, newest first. Versions follow the git tags
(`v5.9.0` … ); the version in `package.json`, `pyproject.toml` and the README badge must
match the latest entry (a test enforces it).

## [6.0.0] - 2026-12-15

The former Multi-AutoML-Interface project is now part of this one, with its git history. Its own
repository is discontinued.

### Added
- **External AutoML engines**: AutoGluon, FLAML, H2O AutoML and Lale in the AutoML wizard. They run
  as background jobs, and their models are MLflow models with a signature: registry, inference
  playground, What-If, local service, API bundle and Hugging Face push work with them.
- **Multimodal data** (text, image and tabular columns together) and image jobs, with AutoGluon.
- **Same-holdout comparison** of finished jobs in Experiments, across engines.
- **Occlusion map** for image classifiers of external engines in the inference playground.
- **Excel uploads** (`.xlsx`, `.xls`, with a choice of sheet) in Data and in batch inference.
- Settings of the external engines: FLAML's estimators and maximum number of trials; H2O's maximum
  number of models, excluded algorithms and class balancing.
- **Multi-label, multi-task and multi-output regression** with all four engines, one model per column.
- **No time limit** for AutoGluon, FLAML, H2O and the custom mode of the Studio's engine.
- **ONNX**: export of FLAML's scikit-learn models, and prediction with any ONNX file that reads
  table rows, on the Registry page.
- `demo/`, the entry point and lock of the online demo, without PyTorch. A CI job tests it.
- **Strict CV** in the validation step: the preprocessing is refitted in every fold.
- `requirements-lite.txt`, a lock without AutoGluon, H2O and Lale, and `scripts/update_locks.py` to
  regenerate the locks. New extras: `flaml`, `autogluon`, `h2o`, `lale`, `engines`.
- CI: an `engines` job that trains every engine, an `audit` job with a reviewed list of exceptions,
  and `security-bump.yml`, which opens pull requests with security fixes.
- Docker: a Java runtime for H2O and the `REQUIREMENTS` build argument.

### Changed
- **The desktop installers bring their own Python**, with the packages of `requirements-lite.txt`.
  The installed app keeps its data in a per-user folder instead of its installation folder.
- The locks resolve on Windows, Linux and Apple Silicon macOS (14 or newer). Intel Macs are not
  supported. `transformers` moved to version 5.
- Cancelling a job ends every process it started and marks its MLflow run as killed. Closing the
  app stops running jobs.
- Links in the desktop app open in the system browser.

### Fixed
- **Binary ROC AUC on the holdout was always 0.5 and log loss was 0.0** in the Studio's own engine.
  Values stored by earlier versions are wrong.
- The wizard could train on the rows of the previous dataset after another one was selected.
- Pushing a model to the Hugging Face Hub and exporting to ONNX from Experiments failed every time.
- A model registered from Experiments was missing from What-If and from the counters for up to
  five minutes.
- The experiment comparison chart added up the scores of jobs whose names start the same.
- Every new job loaded and drew the whole interface in its own process before training, which added
  many seconds to its start on Windows and macOS.
- Jobs with Deep Feature Synthesis failed whenever there was a test split.
- Training failed at start when PyTorch or Stable Baselines3 was not installed.
- `strict_cv` ignored text columns and failed with stratified folds.
- Uploads with an upper-case extension kept it after being converted to CSV.
- The exported API rejected whole numbers and empty values in decimal columns.
- The desktop app did not start from a folder with a space in its path.
- Text models of Multi-AutoML-Interface trained but could not be loaded again.

### Not carried over
- PyCaret, TPOT and AutoKeras.
- Downloads from the Hugging Face Hub, DVC, low disk space warnings and the Render configuration.
  See section 6.1 of the documentation.

## [5.12.0] - 2026-11-04

### Added
- **Object detection and pose estimation** train from COCO archives (Faster R-CNN /
  Keypoint R-CNN) and are offered in the Vision Studio; metrics are precision, recall and
  F1 at IoU 0.5, plus PCK for pose.
- **Serving API hardening** (`api.py`): per-caller rate limit, row and body-size caps,
  constant-time API-key comparison, `GET /metrics` (Prometheus text, API-key protected),
  `GET /models` and `POST /models/reload` to list and switch the served pipeline, and
  telemetry retention (`TELEMETRY_RETENTION_DAYS`). Unexpected errors no longer echo the
  exception text to the caller.
- **Scheduled drift alerts**: `python -m src.core.drift_monitor` compares serving telemetry
  with a Data Lake baseline, appends alerts to `data_lake/monitoring/alerts.jsonl` and can
  POST them to a webhook. Exit code `2` means drift, so cron/CI can act on it.
- `pyproject.toml` with dependency extras (`vision`, `nlp`, `rl`, `box2d`, `dev`), pytest,
  coverage and ruff configuration. `requirements.txt` stays the frozen, tested lock.
- CI: a `lint` job (ruff), coverage report, Hugging Face model cache, and a `compose` job
  that validates `docker-compose.yml`. Docker health checks for the image and for the
  `api` and `dashboard` services.
- Desktop: app icon (`assets/icon.png`), `AUTOMLOPS_PYTHON` override, a readable error page
  when Python or Streamlit cannot start, and optional code signing through repository
  secrets in both desktop workflows.
- Tests: `test_api_hardening.py`, `test_drift_monitor.py`, `test_streamlit_sections.py`
  (every section renders) and `test_docs_consistency.py`, which fails when versions,
  endpoints, environment variables, test files, modules, workflows, pinned packages, RL
  environments or task types stated in the docs stop matching the code.

### Changed
- The single-file GUI was split into `src/ui/` (theme, sidebar, shared components and one
  module per section) and the classical engine's estimators, metrics and persistence
  helpers moved to `src/engines/estimators.py`, `metrics.py` and `model_info.py`. Public
  imports are unchanged (`classical.py` re-exports them, so old pickles still load).
- The registry loads a registered model by the flavour it was logged with; torch models
  are logged in a serialisation format MLflow can write; the upload filename guard moved
  where it can be tested.
- The dev container uses Python 3.13 like CI and Docker, and no longer disables
  Streamlit's CORS/XSRF protection. The exported API bundle's Dockerfile uses
  `python:3.13-slim`.
- `.gitignore` uses rooted paths instead of broad globs such as `*models*`, `*cat*`,
  `*.txt` and `*.csv`, which silently ignored legitimate new source files.
- `transformers` moved from the yanked 4.57.0 release to 4.57.1. `deepchecks` and
  `opencv-python` were removed from `requirements.txt`: nothing imports them.
- The sidebar shows the version from `src.__version__`; `.env.example` is in English.

### Fixed
- The RL environment list offered `LunarLander-v2` and `LunarLanderContinuous-v2`, which
  Gymnasium 1.x removed. It now lists `LunarLander-v3`, and Box2D environments only
  appear when Box2D is installed.
- Stopping the local API service on Windows left uvicorn listening when the app ran from
  a virtual environment (the venv launcher is a separate process from the interpreter it
  starts); the whole process tree is now terminated.
- Training no longer leaves `catboost_info/`, `report_error_*.txt` or `error_trace.txt`
  in the working directory.
- README and `docs/DOCUMENTATION.md` claimed object detection and pose estimation raise
  `NotImplementedError`, that Deepchecks reports exist, that `DriftDetector` is unused by
  the GUI, a Node.js 20 requirement, a hardcoded Electron port, a required `.env` for
  Compose, and stale file sizes, CI workflows, test tables and error codes. All corrected.

## [5.11.1] - 2026-09-29
### Fixed
- Desktop: stop hardcoding the UI port; remove unused imports.

## [5.11.0] - 2026-09-29
### Fixed
- Docker: a fresh clone starts without `.env`; one MLflow version behind client and UI.
- SHAP: explain boosted trees through the booster; plot local explanations for the shapes
  shap 0.5 returns; bump shap.
- Serving: resolve the artifact the registry points at; the shipped API answers with
  predictions instead of HTTP 500.
- UI: wizard choices reach training and results are no longer invented; feature count is
  read from the model signature.
- Vision: honest train/validation split. Notebook generator produces a runnable notebook.
- Drift: one detector shared by the Data and Monitoring panels.

## [5.10.0] - 2026-09-29
### Fixed
- Task types that could not finish training (several engines) now train; the UI offers only
  targets and tasks the engine can use.

## [5.9.0] - 2026-09-28
### Added
- GitHub Release per tag (`release.yml`); tracking falls back to cloudpickle when skops
  rejects a model.
### Changed
- Raised pinned packages to versions with published security fixes; `mlflow.db` is no
  longer tracked.
