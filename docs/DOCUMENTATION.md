# AutoMLOps Studio — Project Documentation

> Comprehensive technical reference for the AutoMLOps Studio codebase (version 6.0.0).
> Facts stated here that can be checked mechanically (versions, endpoints, environment
> variables, test files, source modules, workflows, pinned packages, external engines, RL
> environments) are
> verified by `tests/test_docs_consistency.py`, so a change that makes them stale fails CI.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Installation & Setup](#3-installation--setup)
4. [Running Guide](#4-running-guide)
5. [Module Reference](#5-module-reference)
   - [src/core](#51-srccore)
   - [src/engines](#52-srcengines) (with the external engines)
   - [src/tracking](#53-srctracking)
   - [src/deploy and src/utils](#54-srcdeploy-and-srcutils)
   - [src/ui](#55-srcui)
6. [Supported Tasks & Models](#6-supported-tasks--models)
7. [Data & Storage Layout](#7-data--storage-layout)
8. [API Reference](#8-api-reference)
9. [Testing](#9-testing)
10. [CI/CD](#10-cicd)
11. [Deployment](#11-deployment)
12. [Troubleshooting & Known Limitations](#12-troubleshooting--known-limitations)

---

## 1. Overview

AutoMLOps Studio is an end-to-end machine learning operations platform that
combines automated model training (AutoML, with its own engine and with AutoGluon,
FLAML, H2O AutoML and Lale), reinforcement learning, computer vision, experiment tracking, model registry, deployment tooling, and production
monitoring into a single desktop/web application.

The project is licensed under the **MIT License** (Copyright (c) 2026 Pedro
Morato Lahoz). Release notes are in `CHANGELOG.md`. Version 6.0.0 merged the
Multi-AutoML-Interface project into this one; its git history is part of this repository.

### 1.1 Main Components

| Component | File(s) | Role |
|---|---|---|
| **Streamlit GUI** | `app.py`, `src/ui/` | `app.py` sets up the page, applies the theme, renders the sidebar and routes to one module per section in `src/ui/sections/`. The sidebar offers **8 sections**: Overview, Data, AutoML, Reinforcement Learning, Experiments, Registry & Deploy, Monitoring, and What-If Simulator. Together they host the wizard-style AutoML pipeline, the data lake browser, drift analysis (a KS / chi-square detector), RL training UI, experiment/job dashboard, model registry, deployment actions, and telemetry-based production drift monitoring. |
| **FastAPI serving API** | `api.py` | A model-serving service (`AutoML Model Serving API`) with health probes, an API-key-protected `/predict` endpoint, a per-caller rate limit, request-size caps, Prometheus metrics and model listing/reload. It loads the newest `.pkl` pipeline from `models/` and logs every prediction to a SQLite telemetry store. |
| **Engine facade** | `automl_engine.py` | A compatibility facade re-exporting `AutoMLDataProcessor`, `AutoMLTrainer` (an adapter subclass over the classical engine), `RLTrainer`, `TransformersWrapper`, `load_pipeline` / `save_pipeline`, and availability flags. Used by `api.py` and tests. |
| **Electron desktop wrapper** | `electron-main.js`, `electron-preload.js`, `error_loading.html`, `package.json` | Packages the Streamlit app, and the Python it needs, as a desktop application. Spawns a headless Streamlit server as a child process and loads it in a Chromium window. |
| **Docker stack** | `Dockerfile`, `docker-compose.yml` | Containerized deployment: a standalone image for Hugging Face Spaces (port 7860) and a 3-service compose stack (API, dashboard, MLflow UI), all with health checks. |
| **Hugging Face Spaces** | `Dockerfile` | The Dockerfile follows the HF Spaces convention (`EXPOSE 7860`, Streamlit on port 7860) for a public demo deployment. |

Supporting packages:

- `src/core` — data processing, orchestration, data lake, drift detection and
  scheduled drift alerts, API bundle export, and reproducible-notebook generation.
- `src/engines` — classical AutoML (with its custom estimators, metrics and model
  persistence helpers), computer vision, reinforcement learning, stability analysis,
  and PyTorch time-series models.
- `src/engines/external` — AutoGluon, FLAML, H2O AutoML and Lale: the task catalog, the
  job runner, and the MLflow model that serves all four.
- `src/tracking` — background job management, MLflow tracking/registry, and
  inference telemetry.
- `src/deploy`, `src/utils` — Hugging Face deployment, SHAP explainers,
  consumption-code generation, and the "5 Pillars of ML" model profile.
- `src/ui` — the Streamlit theme, sidebar, shared widgets and the section modules.
- `scripts/` — lock updates (`update_locks.py`), the audit's tolerated advisories
  (`audit_exceptions.py`) and the bundled Python of the desktop app
  (`prepare_python_runtime.js`).
- `debug_manager.py` — a manual debug script that submits a dummy
  classification job to `TrainingJobManager` and prints a JSON summary.

---

## 2. Architecture

### 2.1 High-Level Flow

1. The **Streamlit GUI** (`app.py` and `src/ui/`) collects user configuration (task
   type, dataset, hyperparameter search settings, ensemble options, etc.) through
   its wizard-style interface.
2. Training jobs are submitted to the **`TrainingJobManager`**
   (`src/tracking/manager.py`), which launches each job as an isolated
   **multiprocessing `spawn` worker** subprocess with dedicated log/status
   queues and a pause event.
3. Workers execute the **preprocessing** (`AutoMLDataProcessor`) and the
   selected **engine** (`AutoMLTrainer`, `CVAutoMLTrainer`, or `RLTrainer`). For an
   external engine the worker calls `run_external_job` instead, which hands the engine
   the raw columns.
4. Every run is tracked in **MLflow** using a SQLite backend
   (`sqlite:///mlflow.db`) with artifacts stored in `mlruns/`. Winning
   pipelines can be registered in the MLflow model registry.
5. The **`WhiteboxNotebookGenerator`** produces a reproducible Jupyter notebook
   of the winning pipeline, which is logged to MLflow as an artifact.
6. Registered/exported models can be **deployed** to Hugging Face Hub or
   exported as a standalone FastAPI bundle, or served by the local
   `api.py` from `models/`.
7. In production, `api.py` records every prediction into the
   **`TelemetryStore`** (SQLite, WAL mode). The GUI's Monitoring section reads
   this telemetry to perform **drift monitoring** of incoming inference data, and
   `python -m src.core.drift_monitor` does the same on a schedule and raises alerts.

### 2.2 Diagram

```
                          ┌───────────────────────────────────────────────┐
                          │                Streamlit GUI                  │
                          │  app.py → src/ui (8 sections: Overview, Data, │
                          │  AutoML, RL, Experiments, Registry & Deploy,  │
                          │  Monitoring, What-If Simulator)               │
                          └───────┬───────────────────────────▲───────────┘
                                  │ submit / pause / cancel   │ status & logs
                                  ▼                           │
                          ┌───────────────────┐               │
                          │ TrainingJobManager│               │
                          │ (src/tracking/    │               │
                          │  manager.py)      │               │
                          └───────┬───────────┘               │
                                  │ multiprocessing (spawn)   │
                ┌─────────────────┼─────────────────┐         │
                ▼                 ▼                 ▼         │
        ┌──────────────┐  ┌───────────────┐  ┌────────────────┐│
        │ AutoMLTrainer│  │CVAutoMLTrainer│  │ RLTrainer /    ││
        │ (classical)  │  │  (vision)     │  │OfflineRLTrainer││
        │ or external  │  │               │  │                ││
        │ engine runner│  │               │  │                ││
        └──────┬───────┘  └──────┬────────┘  └──────┬─────────┘│
               │                 │                  │          │
               ▼                 ▼                  ▼          │
        ┌──────────────────────────────────────────────┐      │
        │              MLflow Tracking                 │      │
        │  sqlite:///mlflow.db  +  mlruns/ artifacts   │      │
        │  (optional DagsHub remote tracking)          │      │
        └──────────────────┬───────────────────────────┘      │
                           │ registry                         │
                           ▼                                  │
        ┌──────────────────────────────────────────────┐      │
        │ Registry & Deploy: HF Hub (hf_deploy),       │      │
        │ API bundle export (api_exporter), models/    │      │
        └──────────────────┬───────────────────────────┘      │
                           │ newest *.pkl                     │
                           ▼                                  │
        ┌───────────────────────────────┐    telemetry read   │
        │ FastAPI serving (api.py:8000) │─────────────────────┘
        │  POST /predict (x-api-key)    │
        └──────────────┬────────────────┘
                       │ each prediction
                       ▼
        ┌───────────────────────────────┐   ┌──────────────────────────┐
        │ TelemetryStore (SQLite WAL)   │──►│ drift_monitor (cron/CI): │
        │ data_lake/monitoring/         │   │ alerts.jsonl + webhook   │
        │ telemetry.db (inference_logs) │   └──────────────────────────┘
        └───────────────┬───────────────┘
                        └──► drift monitoring in the GUI
```

### 2.3 Key Design Decisions

- **Process isolation for training**: each job runs in a `spawn`-mode
  subprocess so long trainings never block the GUI and can be paused,
  resumed, or cancelled. A thin entry shim (`src/tracking/worker.py`) exists
  to avoid Windows spawn pickling issues. The workers are not daemon processes, because
  engines start processes of their own (data loaders, H2O's Java cluster). Cancelling ends
  the whole process tree, and a worker stops by itself when the app that started it is gone.
- **One scoring path**: `src/engines/metrics.py` computes the holdout metrics of every
  engine. Each job stores a fingerprint of its holdout rows, and only jobs with the same
  fingerprint are compared.
- **External models are MLflow models**: each one is logged with its own loading code, its
  input signature and its pinned packages, so the registry, the What-If page and an
  exported API bundle use it without knowing the engine.
- **Local-first MLflow**: the default tracking URI is
  `sqlite:///mlflow.db` with `mlruns/` as the artifact root, so the whole
  platform works offline; DagsHub credentials can optionally point tracking
  to a remote repository.
- **Telemetry loop for monitoring**: rather than an external monitoring
  stack, prediction telemetry is written to SQLite by `api.py` and analyzed
  directly by the GUI's Monitoring section and by the scheduled drift check.
- **Section modules over one script**: each GUI section is a `render()`
  function in its own module; shared imports and cached data fetchers live in
  `src/ui/common.py`, which section modules star-import.

---

## 3. Installation & Setup

### 3.1 Requirements

- **Python 3.13** (the Dockerfile base image is `python:3.13-slim`, CI runs on
  Python 3.13, and the devcontainer uses a Python 3.13 image).
- Node.js 22 is only required if you build the Electron desktop app (the build
  workflows use it).
- A **Java runtime** is only required for H2O AutoML (found on `PATH` or through
  `JAVA_HOME`). The Docker image and the dev container include one.
- macOS needs an Apple Silicon Mac with version 14 or newer, because `onnxruntime` publishes
  no wheel for anything older, plus `brew install libomp` for XGBoost and LightGBM. Intel Macs
  are not supported: several pinned packages no longer publish builds for them.
- `requirements.txt` is the frozen lock with every engine and the test tools; CI and Docker
  install it. `requirements-lite.txt` leaves out AutoGluon, H2O, Lale and the test tools;
  the desktop installers carry it. `demo/requirements.txt` also leaves out PyTorch and what
  depends on it, for the online demo (see 11.6). All of them resolve on Windows, Linux and Apple Silicon macOS, and on Windows
  they bring the CPU build of PyTorch. `pyproject.toml` lists only the direct
  dependencies as compatible ranges, with extras for custom installs (see 3.2).

To change a dependency, edit `pyproject.toml` and regenerate the locks (needs
`pip install uv pip-audit`):

```bash
python scripts/update_locks.py                      # after editing pyproject.toml
python scripts/update_locks.py --upgrade streamlit  # move one package
python scripts/update_locks.py --fix-audit          # move what pip-audit can fix
```

Versions that nothing asks to move stay as they are. Notable versions in `requirements.txt`:

| Package | Version |
|---|---|
| streamlit | 1.68.0 |
| fastapi | 0.168.1 |
| uvicorn | 0.57.0 |
| mlflow | 3.18.1 |
| optuna | 5.1.0 |
| scikit-learn | 1.7.2 |
| xgboost | 3.4.1 |
| lightgbm | 4.7.0 |
| catboost | 1.2.10 |
| torch | 2.13.0 |
| torchvision | 0.28.0 |
| transformers | 5.14.1 |
| stable_baselines3 | 2.9.2 |
| gymnasium | 1.4.0 |
| d3rlpy | 2.8.0 |
| shap | 0.54.1 |
| autogluon-tabular | 1.6.3 |
| autogluon-multimodal | 1.6.3 |
| flaml | 2.8.0 |
| h2o | 3.46.0.12 |
| lale | 0.9.6 |
| pytest | 9.2.0 |

### 3.2 Install Steps

```bash
# 1. Clone the repository and enter it
git clone https://github.com/PedroM2626/AutoMLOps-Studio.git
cd AutoMLOps-Studio

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# 3. Install dependencies (large download: includes PyTorch, several GB)
pip install -r requirements.txt
# or, without AutoGluon, H2O and Lale:
# pip install -r requirements-lite.txt
```

Custom installs, using the extras in `pyproject.toml`:

| Command | Adds |
|---|---|
| `pip install -e .` | core (tabular AutoML, MLflow, Streamlit, FastAPI) |
| `pip install -e ".[vision]"` | torch, torchvision, pillow (vision engine and LSTM/TCN forecasters) |
| `pip install -e ".[nlp]"` | torch, transformers, sentence-transformers |
| `pip install -e ".[rl]"` | gymnasium, stable-baselines3, d3rlpy, pygame, torch |
| `pip install -e ".[box2d]"` | Box2D, which enables LunarLander and BipedalWalker (needs a C++ toolchain and SWIG where no wheel exists) |
| `pip install -e ".[flaml]"`, `".[autogluon]"`, `".[h2o]"`, `".[lale]"` | one external engine; `".[engines]"` installs the four |
| `pip install -e ".[dev]"` | pytest, pytest-mock, pytest-cov, httpx, ruff |

### 3.3 Environment Configuration (`.env`)

Copy the example file and fill in the values:

```bash
cp .env.example .env      # Windows (PowerShell): Copy-Item .env.example .env
```

| Variable | Required | Description |
|---|---|---|
| `API_SECRET_KEY` | **Required by `api.py`** | Shared secret for the serving API. The FastAPI app raises a startup error if it is missing, and protected routes validate the `x-api-key` header against it. |
| `MLFLOW_TRACKING_URI` | Optional | Defaults to `sqlite:///mlflow.db` when unset. |
| `MLFLOW_TRACKING_USERNAME` | Optional | DagsHub username for remote MLflow tracking. |
| `MLFLOW_TRACKING_PASSWORD` | Optional | DagsHub token/password for remote MLflow tracking. |
| `API_MAX_ROWS` | Optional | Most rows accepted by one `/predict` call (default 1000; more returns `413`). |
| `API_MAX_BODY_BYTES` | Optional | Largest request body accepted (default 5000000; more returns `413`). |
| `API_RATE_LIMIT_PER_MINUTE` | Optional | `/predict` calls allowed per caller address per minute (default 120; beyond that `429` with a `Retry-After` header). |
| `TELEMETRY_RETENTION_DAYS` | Optional | Telemetry rows older than this many days are deleted when the API starts (default 90). |
| `DRIFT_ALERT_WEBHOOK` | Optional | URL that `python -m src.core.drift_monitor` POSTs drift alerts to. |
| `H2O_MAX_MEMORY` | Optional | Memory of the Java cluster started by an H2O training job (default `2G`). |
| `H2O_SERVING_MEMORY` | Optional | Memory of the Java cluster started to predict with an H2O model (default `1G`). |
| `LOG_LEVEL` | Unsupported | Not read anywhere in the code. |
| `MODEL_REGISTRY_PATH` | Unsupported | Not read; the registry path is hardcoded to `models/`. |
| `DATA_LAKE_PATH` | Unsupported | Not read; the data lake path is hardcoded to `./data_lake`. |
| `IS_ELECTRON_APP` | Automatic | Set automatically by `electron-main.js`; do not set manually. |
| `AUTOMLOPS_PYTHON` | Optional (desktop) | Path of the Python interpreter the desktop app should use. |

### 3.4 Streamlit Configuration

`.streamlit/config.toml` configures the server:

- `[server]`: `headless = true`, `enableCORS = false`, `port = 8501`
- `[browser]`: `gatherUsageStats = false`

### 3.5 Devcontainer

`.devcontainer/devcontainer.json` provides a GitHub Codespaces /
VS Code devcontainer based on a **Python 3.13** (bookworm) image. It installs
`requirements.txt` and a Java runtime, and starts Streamlit on port 8501 with Streamlit's default
CORS and XSRF protection left on.

---

## 4. Running Guide

### 4.1 Streamlit GUI (local)

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501**. The sidebar provides the 8 navigation
sections: Overview, Data, AutoML, Reinforcement Learning, Experiments,
Registry & Deploy, Monitoring, and What-If Simulator.

### 4.2 Model Serving API (local)

```bash
# Requires API_SECRET_KEY in .env
python api.py
# or
uvicorn api:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000/docs** for the interactive OpenAPI docs.
Authentication uses the `x-api-key` header compared (in constant time) against
`API_SECRET_KEY`. See [Section 8](#8-api-reference) for the full endpoint
reference and curl examples.

### 4.3 MLflow UI

The default tracking URI is `sqlite:///mlflow.db` with artifacts under
`mlruns/`, so launch the UI with an explicit backend store:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root mlruns --port 5000
```

Open **http://localhost:5000**.

### 4.4 Docker Compose Stack

`docker-compose.yml` defines three services, all mounting the repository at
`/app`, restarting unless stopped, and exposing a health check (except `mlflow`).
The `api` and `dashboard` services read `.env` through an optional `env_file`
entry (`required: false`), so a fresh clone without `.env` still starts the
containers; the `api` service then exits because `API_SECRET_KEY` is missing.

| Service | Command / Image | Container port | Host port |
|---|---|---|---|
| `api` | `uvicorn api:app --host 0.0.0.0 --port 8000` (health: `/health/live`) | 8000 | **8000** |
| `dashboard` | Streamlit (`app.py`), depends on `api` (health: `/_stcore/health`) | 8501 | **8501** |
| `mlflow` | builds this repo's image so client and UI share one mlflow version, `mlflow ui --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////app/mlflow.db --default-artifact-root /app/mlruns` | 5000 | **5000** |

```bash
# Create .env first (the api service fails without API_SECRET_KEY)
docker compose up --build
```

Then open http://localhost:8501 (GUI), http://localhost:8000 (API),
and http://localhost:5000 (MLflow UI).

### 4.5 Hugging Face Spaces

The root `Dockerfile` follows the HF Spaces Docker convention:
`EXPOSE 7860` and a CMD that starts Streamlit on port **7860**. Pushing the
repository to a Space of type "Docker" runs the GUI at the Space URL.

### 4.6 Electron Desktop App

```bash
npm install      # install electron and electron-builder
npm start        # run the desktop app from the source code (electron .)
npm run runtime  # build the Python that goes into the installers, under runtime/
npm run dist     # runtime + installers (electron-builder, --publish never)
```

`npm run runtime` needs `uv` in the Python on `PATH` (`pip install uv`; `PYTHON_BIN` points to
another interpreter). It downloads a standalone Python 3.13, installs `requirements-lite.txt`
into it and checks that the main packages import. An unchanged runtime is reused.
`RUNTIME_REQUIREMENTS=requirements.txt` bundles every engine instead, for a private build:
the result is larger than the 2 GiB GitHub accepts for a release file. On Linux the CPU build of
PyTorch is used.

How it works: `electron-main.js` picks a free port (8501 when available,
otherwise an OS-assigned one) and resolves the Python interpreter in this order:
the `AUTOMLOPS_PYTHON` environment variable, `venv/Scripts/python.exe` (or
`venv/bin/python`) next to the app, the bundled runtime, then the system `python` /
`python3`. An installed app has no `venv/`, so it uses the bundled runtime. It first
checks that the interpreter can `import streamlit`; if not, the window shows
`error_loading.html` with the reason. Otherwise it spawns
`python -m streamlit run app.py --server.headless true` on that port, loads
`http://127.0.0.1:<port>` in a BrowserWindow (retrying for up to 60 seconds, then
falling back to the error page), sets `IS_ELECTRON_APP=true`, and kills the Python
process on quit. `electron-preload.js` exposes
`window.electronAPI = { isDesktop: true, platform }` via contextBridge. Links to other
sites open in the system browser.

The installed app works in a per-user folder, so data survives an update:
`%APPDATA%\automlops-studio-desktop\workspace` on Windows,
`~/.config/automlops-studio-desktop/workspace` on Linux and
`~/Library/Application Support/automlops-studio-desktop/workspace` on macOS. `mlflow.db`,
`mlruns/`, `data_lake/`, `models/` and an optional `.env` live there. Run from the source code,
the app uses the repository folder.

Build targets per platform (configured in `package.json`, `asar: false`, icon
`assets/icon.png`):

| Platform | Target |
|---|---|
| Windows | `nsis` installer (`.exe`) |
| Linux | `AppImage` |
| macOS | `dmg` |

The installers contain Python 3.13 with `requirements-lite.txt`, which means the Studio's
engine and FLAML. For AutoGluon, H2O or Lale, set `AUTOMLOPS_PYTHON` to a Python 3.13
environment with `requirements.txt` installed. The Windows installer of 6.0.0 measured about
700 MB, and 2.8 GB once unpacked.

Code signing is optional and off by default. To sign, add the repository
secrets `WIN_CSC_LINK` / `WIN_CSC_KEY_PASSWORD` (a base64 `.pfx` and its
password) and/or `MAC_CSC_LINK` / `MAC_CSC_KEY_PASSWORD`; `electron-builder`
picks them up in both `build-electron.yml` and `release.yml`. Without them the
installers are built unsigned (Windows SmartScreen and macOS Gatekeeper will warn).

### 4.7 Scheduled drift check

```bash
python -m src.core.drift_monitor --dataset my_training_data --since-days 7
```

See [`drift_monitor.py`](#51-srccore) for details. Schedule it with cron,
Windows Task Scheduler or a CI schedule and act on the exit code.

---

## 5. Module Reference

### 5.1 `src/core`

#### `processor.py` — `AutoMLDataProcessor`

- **Purpose:** end-to-end tabular preprocessing built on sklearn
  `ColumnTransformer` / `Pipeline`.
- **Constructor:** `AutoMLDataProcessor(target_column, task_type, data_type,
  date_col, forecast_horizon, nlp_config, scaler_type, semi_supervised,
  enable_dfs, dfs_depth, impute_strategy, impute_fill_value, encoding_mode,
  onehot_cardinality_threshold, clip_outliers, outlier_lower_q,
  outlier_upper_q, ts_clustering_config)`.
- **Methods:** `fit_transform(df, nlp_cols)` and `transform(df)`.
- **Capabilities:** configurable scalers (`auto`/`standard`, `none`,
  `minmax`, `robust`, `maxabs`, `quantile`, `power` — see
  `build_scaler()`), OneHot/Ordinal encoders with selectable encoding
  mode and cardinality threshold, selectable imputation strategy,
  optional Winsorization (`Winsorizer`); temporal feature engineering (hour,
  day-of-week, etc., plus lags and rolling mean/std — including lags derived
  from encoded categorical targets for Forecast/TS Classification); **TS
  Clustering windowing** (`_apply_ts_windows`: sliding-window summary
  features); configurable **NLP text vectorization** (`nlp_config`: TF-IDF,
  Bag-of-Words counts, binary Bag-of-Words, feature hashing, contextual
  embeddings, or raw passthrough; cleaning modes standard / god_mode /
  none; n-gram range, vocabulary cap, stop words); semi-supervised
  label handling (`-1` / NaN treated as unlabeled); optional featuretools DFS, recomputed
  for new rows with the features chosen in training.

#### `trainer.py` — `TransformersWrapper`

- **Purpose:** fine-tunes Hugging Face transformers
  (BERT / DistilBERT / RoBERTa / DeBERTa) for text classification/regression
  via PyTorch, exposing an sklearn-compatible `fit` / `predict` /
  `predict_proba` interface.
- **Constructor:** `TransformersWrapper(model_name, task, epochs, learning_rate)`.
- **Helpers:** `get_ensemble_display_name()`; model-key sets
  `_ENSEMBLE_MODEL_KEYS` and `_DL_MODEL_KEYS`. Falls back gracefully when
  given vectorized (non-text) input.

#### `orchestrator.py` — `AutoMLOrchestrator`

- **Purpose:** UI-independent facade over the three engine families.
- **Constructor:** `AutoMLOrchestrator(config)`.
- **Methods:** `submit_classical_job(job_manager)`, `run_vision_training(...)`,
  `run_rl_training()`.
- **Artifacts:** RL results are saved to `models/rl/rl_agent_{env}_{algo}`.

#### `data_lake.py` — `DataLake`

- **Purpose:** filesystem-backed versioned dataset catalog.
- **Constructor:** `DataLake(base_path="./data_lake")`.
- **Methods:** `list_datasets`, `list_versions`, `get_version_info`,
  `load_version` (csv / xlsx / xls / json / parquet / txt / zip), `save_raw_file`,
  `save_dataframe`, `delete_version`; versions are stored as
  `v_YYYYMMDD_HHMMSS.<ext>` and guarded against path traversal.
  `DatasetVersion` is the accompanying dataclass.

#### `drift.py` — `DriftDetector`

- **Purpose:** statistical drift detection.
- **API:** `DriftDetector.detect_drift(reference_data, current_data, threshold=0.05)`
  — KS test for numeric columns, chi-squared for categorical columns
  (categoricals with more than 50 levels are reported as not tested).
- **Consumers:** the Data page drift tab, the Monitoring page drift matrix, and
  `drift_monitor.py`.

#### `drift_monitor.py` — scheduled drift alerts

- **Purpose:** compare serving telemetry with a Data Lake baseline outside the GUI.
- **CLI:** `python -m src.core.drift_monitor --dataset NAME [--version V]
  [--since-days 7] [--threshold 0.05] [--min-rows 30] [--webhook URL]`.
- **Behaviour:** loads the newest (or given) dataset version as the baseline and the
  telemetry of the last N days, drops the `__timestamp` / `__model_version` /
  `__prediction` metadata columns, and runs `DriftDetector` on the shared columns.
- **Exit codes:** `0` no drift, `2` drift detected, `3` not enough comparable
  telemetry (fewer than `--min-rows` rows, no shared columns, or no baseline).
- **Alerts:** on drift, a JSON line (time, threshold, rows compared, drifted features
  and their statistics) is appended to `data_lake/monitoring/alerts.jsonl` and, when
  `--webhook` or `DRIFT_ALERT_WEBHOOK` is set, POSTed to that URL.
- **API:** `check_drift(baseline, telemetry, threshold, min_rows)` and
  `record_alert(summary, log_path, webhook)`.

#### `api_exporter.py` — `export_model_api`

- **Purpose:** standalone API bundle export.
- **API:** `export_model_api(model_name, version) -> zip path`. Pulls a
  registered model from MLflow and bundles a self-contained FastAPI app,
  a requirements file, and a Dockerfile (`python:3.13-slim`, port 8000)
  into a zip archive. Models of external engines are supported; the Dockerfile of an
  H2O model also installs a Java runtime. Wired into the Registry & Deploy section of the GUI.

#### `onnx_inference.py` — `OnnxTableModel`

- **Purpose:** predict table rows with an ONNX file, made here or elsewhere. Used by *Predict with
  an ONNX file* on the Registry page.
- **API:** `OnnxTableModel(content).predict(frame, columns)` returns one column per output value.
  It accepts one matrix input or one input per column, of number or text type; inputs with more
  than two dimensions (images) are refused.

#### `notebook_generator.py` — `WhiteboxNotebookGenerator`

- **Purpose:** reproducibility/white-box output of the winning pipeline.
- **API:** `WhiteboxNotebookGenerator(config, best_params, feature_names,
  dataset_path).generate()` produces a Jupyter notebook (including the
  5-Pillars profile). The notebook is written to the current directory as
  `automl_candidate_pipeline_<hex>.ipynb` and logged to MLflow as an
  artifact by the job worker.
- **External engines:** `generate_external_notebook` writes a notebook that trains the same
  engine with the same settings by calling the engine's own library.

### 5.2 `src/engines`

#### `classical.py` — `AutoMLTrainer`

The core AutoML engine (about 3,500 lines).

- **Constructor:** `AutoMLTrainer(task_type, preset, ensemble_config,
  use_ensemble, use_deep_learning, ensemble_mode, n_jobs, data_type,
  semi_supervised)`.
- **Search:** Optuna-driven hyperparameter optimization supporting
  `bayesian`, `random`, and `grid` modes, with presets
  `fast` / `medium` / `test` (the GUI additionally offers `high` and
  `custom`), early stopping, time budgets, and a
  `stability_config`.
- **Ensembles:** `voting` and `stacking` modes.
- **Semi-supervised:** wraps base estimators with `SelfTrainingClassifier`.
- **Additional API:** `get_technical_explanation()`,
  `save_pipeline()` / `load_pipeline()` (joblib), SHAP plots via
  `ModelExplainer`.
- **Re-exports:** `classical.py` re-imports everything that now lives in
  `estimators.py`, `metrics.py` and `model_info.py`, so existing imports
  (and previously pickled pipelines) keep working.

Task types: `classification`, `regression`, `forecast` (including `lstm`
and `tcn` via `PyTorchTimeSeriesRegressor`), `survival_analysis`
(c-index metric, custom `calculate_c_index`), `uplift_modeling`
(s-learner / t-learner, custom `calculate_qini_score`), `clustering`,
`anomaly_detection`, `multi_label`, `multi_task`, `multi_regression`
(multi-output/multivariate regression via `MultiOutputRegressor`),
`ranking`,
`association_rules` (custom pairwise `AssociationRuleMiner` with
support/confidence/lift), and `dimensionality_reduction`.
See [Section 6](#6-supported-tasks--models) for the consolidated model list.

#### `estimators.py` — custom sklearn-compatible estimators

`AssociationRuleMiner`; the outlier detectors `StatisticalZScoreDetector`,
`ModifiedZScoreDetector`, `MahalanobisDetector`, `HBOSDetector`,
`KNNOutlierDetector`, `PCAResidualDetector` and `RollingResidualDetector`; the
density models `DensityKDEWrapper`, `DensityGMMWrapper` and `DensityHistogram`;
`SurvivalTimeRegressor`, `SLearner`, `TLearner`; `QuantileBundleRegressor`
(lower / median / upper quantile fits with split-conformal widening); and
`ConstrainedLDA`.

#### `metrics.py`

`calculate_c_index` (survival concordance) and `calculate_qini_score`
(normalised Qini area for uplift). `holdout_metrics` computes the holdout metrics of every
engine, the Studio's and the external ones, and `holdout_signature` fingerprints the holdout
rows so that only comparable jobs are compared. `LOWER_IS_BETTER` lists the error metrics.

#### `model_info.py`

`get_technical_explanation`, `export_model_to_onnx` (models of the Studio engine), and the joblib
`save_pipeline` / `load_pipeline` pair.

#### `vision.py` — `CVAutoMLTrainer`

- **Constructor:** `CVAutoMLTrainer(task_type='image_classification',
  num_classes=2, backbone='resnet18', multilabel_threshold=0.5)`.
- **Tasks:** `image_classification`, `image_multi_label`
  (`MultiLabelImageDataset` + `label_csv`), `image_segmentation`
  (DeepLabV3-ResNet50 + `mask_dir`), `image_anomaly_detection` (routed through the
  classification branch), `object_detection` (Faster R-CNN ResNet50-FPN) and
  `pose_estimation` (Keypoint R-CNN). Detection and pose read a COCO JSON
  (`annotation_file`, discovered under the data directory when omitted) through
  `CocoDetectionDataset`; pose additionally requires keypoint annotations.
- **Metrics:** classification tasks report accuracy / loss; detection and pose use
  `score_detections`, which does greedy IoU-0.5 matching and reports precision,
  recall and F1 (and PCK for pose) — a scalar mAP would need `pycocotools`.
  `draw_detections` renders predictions on an image.
- **Backbones:** resnet18, resnet50, mobilenet_v2, efficientnet_b0,
  densenet121, vgg16 (classification tasks).
- **Options:** augmentation config; optimizers adam / sgd / rmsprop.
- **Helper:** `get_cv_explanation()`.

#### `reinforcement_learning.py`

- **`RLTrainer`:** trains agents with PPO, DQN, A2C, SAC, or TD3
  (`RLTrainer.ALGORITHMS`), with default hyperparameters plus Optuna search
  spaces, `Monitor` / `VecNormalize` wrappers, custom Gymnasium environment
  loading, early stopping on reward threshold, and checkpointing to
  `tmp/checkpoints`. Logs `rl_config.json` / `rl_config.yaml` artifacts.
- **`StreamlitRLCallback`:** live MLflow metric logging
  (`episode_reward`, `episode_length`, `mean_reward_100`) and trajectory
  capture into the DataLake as `rl_trajectories_<env>`.
- **`OfflineRLTrainer`:** offline RL via d3rlpy.
- **`compare_agents()`:** agent comparison utility.
- **`get_available_rl_environments()`:** the built-in environments are
  CartPole-v1, MountainCar-v0, MountainCarContinuous-v0, Pendulum-v1 and
  Acrobot-v1 (`BUILTIN_RL_ENVIRONMENTS`). LunarLander-v3, BipedalWalker-v3 and
  BipedalWalkerHardcore-v3 (`BOX2D_RL_ENVIRONMENTS`) are listed only when the
  optional Box2D engine imports (`pip install box2d`). Gymnasium 1.x removed the
  `-v2` LunarLander ids, so those are not offered. Custom environments can be
  uploaded through the GUI (stored under `tmp/`).

#### `stability.py` — `StabilityAnalyzer`

- **Constructor:** `StabilityAnalyzer(base_model, X, y, task_type)`.
- **Analyses:** seed stability, data-split stability, and cross-validation
  (KFold / StratifiedKFold / TimeSeriesSplit). Used by the Monitoring
  section ("Model Robustness & Stability").

#### `pytorch_forecast.py` — custom PyTorch forecasters

Despite the filename, this module **does not use the pytorch-forecasting
library**. It implements pure PyTorch models — `LSTMForecaster` and
`TCNForecaster` (with `Chomp1d` / `TemporalBlock`) — wrapped as an sklearn
estimator `PyTorchTimeSeriesRegressor(model_type='lstm' | 'tcn')`, which the
classical engine uses for the `forecast` task.

#### `external/` — AutoGluon, FLAML, H2O AutoML and Lale

| Module | Role |
|---|---|
| `catalog.py` | `ENGINES`: which engine trains which task on which data type. `engines_for()` returns the engines usable here and the reason for each one that is not (package missing, no Java). The catalog is the only place that decides what the app offers. |
| `base.py` | `TrainSpec` (what an engine receives) and `TrainResult` (what it returns). |
| `autogluon_engine.py` | `TabularPredictor` for tables, `MultiModalPredictor` for text, images and mixed columns. Multi-target tasks train one predictor per column. |
| `flaml_engine.py` | FLAML `AutoML`, including its time-series and ranking tasks. |
| `h2o_engine.py` | `H2OAutoML` on a private Java cluster bound to `127.0.0.1`, which ends with the job. One search per target in the same cluster. |
| `lale_engine.py` | Hyperopt over a small planned scikit-learn pipeline, once per target. |
| `images.py` | Reads an image archive (one folder per class, or a CSV of labels) with path checks. |
| `runner.py` | `run_external_job(config)`: prepares the rows, splits the holdout, trains, scores and logs the run, the model and the notebook to MLflow. |
| `serving_model.py` | `EngineModel`, the MLflow model of all four engines. It is logged as the model's own code and imports nothing from `src`, so it loads outside the Studio. |
| `onnx_export.py` | `export_flaml()`: ONNX files from FLAML's scikit-learn models, with its gap filling and the class labels. |
| `saliency.py` | `occlusion_map()`: covers an image patch by patch and measures how much the predicted class loses. |

See [Section 6.1](#61-external-automl-engines) for what they support and their limits.

`src/engines/__init__.py` re-exports the trainers and sets
`CVAutoMLTrainer = None` as a placeholder (vision is imported lazily by the
orchestrator/app).

### 5.3 `src/tracking`

#### `manager.py` — `TrainingJobManager`

- **`JobStatus` enum:** `queued`, `running`, `paused`, `completed`,
  `failed`, `cancelled`.
- **`TrainingJob`:** dataclass describing a job.
- **`TrainingJobManager`:** `submit_job`, `pause_job`, `resume_job`,
  `cancel_job`, `delete_job`, `poll_updates`, `has_running_jobs`, `get_job`.
  Each job is a multiprocessing **spawn** subprocess with log/status queues
  and a pause event.
- **Worker behavior:** `_training_worker` sets the MLflow tracking URI
  (default `sqlite:///mlflow.db`), applies optional DagsHub credentials, runs
  preprocessing + `AutoMLTrainer`, evaluates on a holdout set, generates the
  whitebox notebook, and emits a results dictionary. With `model_source` set to an external
  engine it runs `run_external_job` instead.
- **Stopping:** `cancel_job` ends the worker and every process it started, marks the MLflow
  run as `KILLED` and deletes the job's temporary folder. Closing the app stops running jobs.
  Jobs of external engines cannot be paused (`TrainingJob.can_pause`).

#### `worker.py`

Thin `training_worker_entry()` shim used as the subprocess entry point to
avoid Windows spawn pickling issues.

#### `mlflow.py` — `MLFlowTracker` and registry helpers

- **`MLFlowTracker(experiment_name).log_experiment(...)`:** logs params,
  metrics, and the sklearn model, plus an auto-generated consumption-code
  artifact.
- **Registry helpers:** `get_all_runs`, `get_model_registry`,
  `register_model_from_run`, `get_registered_models`, `get_model_details`,
  `load_registered_model`, `get_run_details`, `get_model_signature`.
- **`ExternalEngineModel`:** what `load_registered_model` returns for an external engine: the
  MLflow model behind `predict` / `predict_proba` / `classes_`, with rows converted to the types
  the model was trained on.
- Includes a `RunInfo` `run_uuid` / `run_id` monkeypatch for compatibility.

#### `telemetry.py` — `TelemetryStore`

- **Constructor:** `TelemetryStore(db_path="data_lake/monitoring/telemetry.db")`.
- **Storage:** SQLite in WAL mode; table `inference_logs` with columns
  `timestamp_utc`, `model_version`, `row_count`, `request_json`,
  `predictions_json`.
- **Methods:** `log_inference` (written by `api.py` on every `/predict`),
  `to_dataframe(since_days)` (one row per payload row, with `__timestamp`,
  `__model_version`, `__prediction`), and `purge_older_than(days)` (retention;
  called by the API at startup).

### 5.4 `src/deploy` and `src/utils`

#### `deploy/hf_deploy.py` — `deploy_to_huggingface`

`deploy_to_huggingface(model_path, repo_id, token, private,
model_card_data, engine)` creates the repository, uploads files/folders, and
generates a model card. A stub `test_inference_hf()` is also provided.
Used from the Registry & Deploy section of the GUI.

#### `utils/explainers.py` — `ModelExplainer`

SHAP-based model explanations, used by `classical.py` to produce SHAP plots.

#### `utils/helpers.py`

- `get_consumption_code()` / `get_cv_consumption_code()`: generate
  ready-to-use model consumption snippets (embedded into MLflow artifacts).
- `generate_model_card()`: model card generation.
- `mask_tracking_uri()` and `safe_upload_filename()`: credential masking and the
  upload filename guard.
- Embeds the default tracking URI
  `MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")`
  into generated code.

#### `utils/pillars.py`

`get_model_pillars_profile(model_name, task_type, params)` implements the
"5 Pillars of ML" profile used by the whitebox notebook generator and tests.

### 5.5 `src/ui`

| Module | Role |
|---|---|
| `common.py` | Shared imports (engines, tracking, Streamlit, pandas, plotly, …), the `st.cache_data` fetchers for runs, models, datasets and run details, and the shared `datalake`. Every UI module star-imports it. |
| `theme.py` | `apply_theme()` injects the dark design system CSS. |
| `sidebar.py` | `render_sidebar()`: section picker, system counters, active dataset, DagsHub connection, tracking URI. Shows the version from `src.__version__`. |
| `components.py` | Wizard header and progress widgets, colored training logs, `prepare_multi_dataset`. |
| `external.py` | Wizard controls of the external engines, what is still missing before a job can be submitted, and the tables that compare jobs on the same holdout. |
| `sections/overview.py` | Overview dashboard. |
| `sections/data.py` | Data upload (CSV, Excel, JSON, Parquet, TXT, ZIP; tables are stored as CSV, and one sheet of a workbook is chosen) and catalog, data preview, drift analysis between two dataset versions. |
| `sections/automl.py` | The wizard-style AutoML pipeline for tabular and vision tasks (the largest module). |
| `sections/reinforcement_learning.py` | Online RL, offline RL and trajectory visualisation. |
| `sections/experiments.py` | Job dashboard, live logs and historic MLflow runs. |
| `sections/registry.py` | Model registry, inference playground, prediction with an ONNX file, Hugging Face deploy and API bundle export. |
| `sections/monitoring.py` | Telemetry drift matrix and model robustness / stability analysis. |
| `sections/whatif.py` | What-If simulator with live predictions and local SHAP explanations. |

Each `sections/*.py` exposes `render()`; `app.py` maps the selected sidebar label to it.

---

## 6. Supported Tasks & Models

Consolidated list of task types handled by `AutoMLTrainer` (classical
engine) and the specialized engines:

| Task type | Engine | Models / algorithms | Metric notes |
|---|---|---|---|
| `classification` | classical | logistic_regression, random_forest, xgboost, lightgbm, extra_trees, decision_tree, svm, linear_svc, knn, mlp, sgd_classifier, passive_aggressive, naive_bayes, ridge_classifier, adaboost, bagging, hist_gradient_boosting, catboost; transformers (bert, distilbert, roberta, deberta); ensembles (voting / stacking) | Also used for **Time-Series Classification** when `data_type='sequential'` (chronological holdout + `TimeSeriesSplit` CV) |
| `regression` | classical | linear_regression, random_forest, xgboost, lightgbm, extra_trees, decision_tree, svm, knn, mlp, ridge, lasso, elastic_net, sgd_regressor, adaboost, bagging, poisson, gamma (GLMs), hist_gradient_boosting, catboost, **quantile_hgb / quantile_gbm** (`QuantileBundleRegressor`, see below); transformers (-reg variants for **NLP regression**: bert-base-uncased-reg, distilbert-base-uncased-reg) | — |
| `forecast` | classical + pytorch_forecast | random_forest, xgboost, extra_trees, catboost, **lstm**, **tcn** (via `PyTorchTimeSeriesRegressor`) | `r2`, `rmse`, `mae`, `mape` |
| `forecast_classification` | classical | Full classification catalog; internally mapped to `classification` with forced temporal behavior: lag features derived from the (encoded) categorical target, chronological holdout splits, and `TimeSeriesSplit` validation | `accuracy`, `f1`, `precision`, `recall`, `roc_auc` |
| `survival_analysis` | classical | `SurvivalTimeRegressor` over hist_gradient_boosting / random_forest / gradient_boosting | c-index (`calculate_c_index`). Needs **two target columns**: duration first, then the event flag |
| `uplift_modeling` | classical | `SLearner` (treatment as a feature), `TLearner` (one model per arm) | Qini coefficient (`calculate_qini_score`): normalised area against random targeting, so ~0 is random and negative is worse than random. Needs **two target columns**: treatment first, then outcome |
| `clustering` | classical | kmeans, agglomerative, dbscan, gaussian_mixture, mean_shift, birch, spectral | `silhouette`, `calinski_harabasz`, `davies_bouldin` |
| `ts_clustering` | classical (processor windowing) | Same clustering catalog. `AutoMLDataProcessor` segments the chosen numeric series into sliding windows (configurable `window_size` / `step`) and extracts per-window summary features (`mean`, `std`, `min`, `max`, `median`, `skew`, `trend`) before clustering | `silhouette` |
| `anomaly_detection` | classical | **11 detectors:** isolation_forest, local_outlier_factor, elliptic_envelope, one_class_svm, zscore_detector, modified_zscore (MAD), mahalanobis (empirical or robust MCD covariance), hbos (Histogram-Based Outlier Score), knn_outlier, pca_residual, rolling_residual (time-series oriented) | `decision_score`; semi-supervised `f1`/`precision`/`recall` when labels (1 = anomaly) are provided |
| `density_estimation` | classical | kernel_density (`KernelDensity` wrapper: bandwidth + kernel search), gaussian_mixture_density (`GaussianMixture` wrapper), histogram_density (independent per-feature histograms) | Held-out `log_likelihood` (maximized); high-dimensional NLP features are first projected with TruncatedSVD |
| `multi_label` | classical | MultiOutputClassifier wrappers over base classifiers | — |
| `multi_task` | classical | MultiOutputClassifier orchestration | — |
| `multi_regression` | classical | Full regression catalog (linear/ridge/lasso/elastic-net, random_forest, xgboost, lightgbm, extra_trees, svr, knn, mlp, …) wrapped with `MultiOutputRegressor` for simultaneous prediction of several continuous targets | `r2`, `rmse`, `mae`, `mape` (uniform average across outputs; `evaluate` also reports `n_outputs` and `per_output_r2`) |
| `ranking` | classical | ranking-aware training | — |
| `association_rules` | classical | custom pairwise `AssociationRuleMiner` (support / confidence / lift) — **not** Apriori/FP-Growth | — |
| `dimensionality_reduction` | classical | pca, truncated_svd, lda (`ConstrainedLDA`, clamped to `min(n_features, n_classes - 1)`), nca, pls | `supervised_separability` (silhouette in the projected space, the only score all five share) plus `explained_variance` where the reducer reports it. A label target is required so the supervised reducers stay trainable |
| `image_classification` | vision | backbone CNNs (resnet18/50, mobilenet_v2, efficientnet_b0, densenet121, vgg16) | `val_acc`, `val_loss` |
| `image_multi_label` | vision | backbone CNNs with `MultiLabelImageDataset` | `val_acc`, `val_loss` |
| `image_segmentation` | vision | DeepLabV3-ResNet50 | `val_score`, `val_loss` |
| `object_detection` | vision | Faster R-CNN ResNet50-FPN trained from a COCO JSON | precision / recall / F1 at IoU 0.5 (`val_acc` carries the F1) |
| `pose_estimation` | vision | Keypoint R-CNN trained from a COCO keypoints JSON | PCK (`val_acc` carries it), plus precision / recall / F1 at IoU 0.5 |
| Reinforcement learning | RL engine | PPO, DQN, A2C, SAC, TD3 (online, stable-baselines3); d3rlpy algorithms (offline) | episode reward metrics |

The table above is the Studio's own engine. The external engines cover part of it, see 6.1.

- **Prediction intervals:** `quantile_hgb` (HistGradientBoosting, `loss='quantile'`) and
  `quantile_gbm` (LightGBM, `objective='quantile'`) fit three models - lower quantile,
  median, upper quantile - in one champion. `predict()` returns the median so the normal
  regression metrics apply, while `predict_intervals()` returns the band widened by a
  split-conformal correction. Raw quantile fits under-cover substantially (a 0.1-0.9 pair
  measured 0.20/0.82 out of sample instead of 0.10/0.90, about 62% where 80% was claimed),
  which is why the correction exists; `evaluate()` reports `interval_coverage` and
  `interval_mean_width` as measured, never as nominal.

Additional cross-cutting capabilities:

- **Hyperparameter search:** Optuna bayesian / random / grid modes with
  `fast`, `medium`, and `test` presets (the GUI additionally offers
  `high` and `custom`), early stopping and time budgets.
- **Ensembles:** voting and stacking.
- **Semi-supervised learning:** `SelfTrainingClassifier` wrapping for
  partially labeled data.
- **Text NLP:** selectable text vectorization (TF-IDF, Bag-of-Words,
  binary Bag-of-Words, feature hashing, Sentence-Transformer embeddings
  or raw-text passthrough) and transformer fine-tuning
  (classification *and* regression heads).
- **Customizable preprocessing** (`AutoMLDataProcessor`):
  - *Feature scaling* (`scaler_type`): `auto` / `standard` (default),
    `none`, `minmax`, `robust`, `maxabs`, `quantile`, `power`
    (Yeo-Johnson). Exposed through `build_scaler()` with sparse-safe
    fallbacks.
  - *Imputation* (`impute_strategy`): `median` (default), `mean`,
    `most_frequent`, `constant` (`impute_fill_value`).
  - *Categorical encoding* (`encoding_mode`): `auto` (one-hot for low
    cardinality, ordinal for high cardinality), `onehot`, or `ordinal`,
    with a configurable `onehot_cardinality_threshold`.
  - *Outlier treatment*: optional Winsorization (`clip_outliers`) that
    clips numeric features to `[outlier_lower_q, outlier_upper_q]`
    quantile bounds before scaling.
  - *Per-model scaling overrides*: `train(..., scaler_overrides={model:
    scaler})` wraps individual models in a
    `Pipeline(model_scaler -> model)` so each algorithm can receive a
    different scaling of the same preprocessed features (also available
    in the GUI Model Selection step).
  - *NLP text preprocessing* (`nlp_config`, GUI panel "📝 NLP Text
    Preprocessing" in wizard Step 5):
    - `vectorizer`: `tfidf` (default), `count` (Bag-of-Words with raw
      term counts), `binary` (Bag-of-Words presence flags), `hashing`
      (stateless feature hashing with fixed width — suited to huge
      vocabularies), `embeddings` (Sentence-Transformers, configurable
      via `embedding_model`, falls back to TF-IDF if unavailable), or
      `passthrough` (raw text kept for Transformer models).
    - `cleaning_mode`: `standard` (lowercase, strip URLs/mentions/
      punctuation), `god_mode` (aggressive normalization + accent
      stripping), or `none` (raw text untouched).
    - `ngram_range` (e.g. `(1,1)`, `(1,2)`, `(1,3)`, `(2,2)`),
      `max_features` vocabulary cap (auto-reduced when several text
      columns are present), `stop_words` toggle with `language`
      selection, and `sublinear_tf` for TF-IDF.

### 6.1 External AutoML engines

In step 3 of the AutoML wizard, choose *External AutoML engine* as the model source and then the
engine. Image tasks offer the same choice in the Vision Studio.

| Engine | Tabular | Text | Text + image + table | Images | Forecast | Needs |
|---|---|---|---|---|---|---|
| **AutoGluon** | classification, regression, `multi_label`, `multi_task`, `multi_regression` | classification, regression | classification, regression | `image_classification`, `image_multi_label` | — | — |
| **FLAML** | the same five, plus ranking | — | — | — | yes | — |
| **H2O AutoML** | the same five | — | — | — | — | a Java runtime |
| **Lale** | the same five | — | — | — | — | — |

**How a job runs**

- With several targets (multi-label, multi-task, multi-output regression), the engine trains one
  model per column and splits the time budget between them.
- The engine receives the raw columns chosen in step 1 and does its own preprocessing. The
  Studio's preprocessing, model selection and tuning steps are skipped.
- A holdout is set aside first and never reaches the engine. `holdout_metrics` scores every
  engine on it. The Experiments page shows *Same holdout* tables for jobs trained on the same
  dataset with the same split, the Studio's jobs included.
- The run, the metrics, the leaderboard, a notebook and the model go to MLflow. The model can be
  registered, used in the inference playground and the What-If page, served with the local
  service, exported as an API bundle and pushed to the Hugging Face Hub.

**Engine notes**

- **AutoGluon:** the quality preset applies to tables. Text, image and mixed data fine-tune a
  pretrained model, downloaded from the Hugging Face Hub on first use. On Windows and macOS the
  training data is loaded in the training process, because starting loader processes there costs
  more than it saves.
- **FLAML:** *Estimators* limits the learners of the search; empty leaves the choice to FLAML.
  *Maximum number of trials* ends the search early and is required without a time limit.
  Forecasting predicts the whole horizon from the dates (multi-step), while the Studio's
  own forecasters predict one step from recent values. Their scores answer different questions.
  It needs one row per date. Ranking needs the column that identifies each query and integer
  relevance grades.
- **H2O AutoML:** the search can be limited by a maximum number of models (ensembles are not
  counted) and by excluding algorithms. *Balance classes* resamples rare classes and changes the
  predicted probabilities. Each job starts its own Java cluster (`H2O_MAX_MEMORY`). A trained model also
  needs Java to predict: loading it starts a local cluster (`H2O_SERVING_MEMORY`) inside the
  serving process. H2O's portable format (MOJO) is not used, because exporting it is reserved to
  H2O's paid edition since 3.46.0.12. The version is fixed at 3.46.0.12, since 3.48 asks for a
  licence to train.
- **Lale:** searches a scaler or PCA followed by a linear model or a random forest. The time budget
  bounds a small number of evaluations per target: 5, or 10 from 300 seconds on.
- **No time limit:** AutoGluon trains every model of the preset to the end. FLAML stops at the
  maximum number of trials and H2O at the maximum number of models, both required in that case.
  Lale has no such option, because its number of evaluations is already fixed. The *custom*
  training mode of the Studio's own engine has the same option: every model runs all its trials.
- **ONNX:** FLAML models are exported from Experiments and from the Registry page when every
  column used is numeric and the best learner is `rf`, `extra_tree`, `lrl1` or `lrl2`.
  Forecasting and ranking are not covered. The file reads one float matrix, with NaN for gaps,
  answers with the original class labels and names its columns in the `feature_names` metadata.
  With several targets the download is a ZIP with one file per target.

**Limits**

- No pause and resume, no semi-supervised training, no SHAP explanation and no
  stability analysis for these models. Image classifiers have an occlusion map in the inference
  playground instead.
- The training budget covers the search. Preparing the data, scoring and saving come on top.
- Loading a registered model runs code stored with it, for these engines and for scikit-learn
  pipelines. Load only models you trained or trust.

**Coming from Multi-AutoML-Interface**

- Not carried over: PyCaret and TPOT (no version of either works with the packages the other
  engines need on Python 3.13), and AutoKeras, which the old project no longer offered because its
  last release fails with the current Keras. AutoGluon forecast there as a regression on lag
  columns; here forecasting is covered by FLAML and by the Studio's own models.
- Functions without an equivalent here: downloading models from the Hugging Face Hub, DVC versioning (the Data Lake
  keeps dated versions instead), low disk space warnings and the Render configuration.
- Its runs are stored in `mlruns/` files and are not imported into the Studio's `mlflow.db`.

---

## 7. Data & Storage Layout

All runtime folders below are git-ignored and created on first use.

| Path | Written by | Content |
|---|---|---|
| `data_lake/<dataset>/v_YYYYMMDD_HHMMSS.<ext>` | `DataLake.save_raw_file` / `save_dataframe` via the GUI upload UI | Versioned user datasets |
| `data_lake/rl_trajectories_<env>/` | `StreamlitRLCallback` (training end) | Saved RL trajectories (CSV) |
| `data_lake/monitoring/telemetry.db` | `TelemetryStore` (api.py `/predict`) | SQLite inference logs (WAL mode) |
| `data_lake/monitoring/alerts.jsonl` | `drift_monitor.py` | One JSON line per drift alert |
| `mlruns/` + `mlflow.db` | MLflow (tracking URI `sqlite:///mlflow.db`, artifact root `mlruns/`) | Experiment metadata and artifacts; RL runs include `rl_config.json` / `rl_config.yaml` |
| `models/` | RL orchestrator saves `models/rl/rl_agent_{env}_{algo}`; `api.py` reads the **newest `*.pkl`** via `load_pipeline` (joblib) | Deployable model artifacts (empty in a fresh checkout) |
| `tmp/best_model`, `tmp/checkpoints` | RL callbacks (EvalCallback / CheckpointCallback) | RL checkpoints |
| `tmp/eval_logs/evaluations.npz` | RL evaluation logging | Evaluation curves |
| `tmp/<custom_env>.py` | GUI custom Gymnasium environment upload | User-defined RL environments |
| `automl_candidate_pipeline_*.ipynb` | `WhiteboxNotebookGenerator` (CWD), then logged to MLflow | Reproducible winning-pipeline notebooks |
| `.runtime_logs/` | Streamlit / desktop runtime | Local log output |

Training no longer drops `catboost_info/` or `report_error_*.txt` files into the
working directory: CatBoost is created with `allow_writing_files=False` and report
failures go to the Python log.

---

## 8. API Reference

The serving API is defined in `api.py` as
`app = FastAPI(title="AutoML Model Serving API", lifespan=lifespan)`.

**Authentication:** every route except `/`, `/health/live` and `/health/ready`
requires the header `x-api-key`, compared in constant time with the
`API_SECRET_KEY` environment variable. A missing header returns `422`, a wrong
key `403 Invalid API Key`, and a server without a configured key `503`.

**Model loading:** at startup (and lazily on first `/predict`), the newest
`.pkl` file in `models/` is loaded via `load_pipeline` into a processor +
model pair. `POST /models/reload` switches to another file without restarting.

**Limits:** `/predict` accepts at most `API_MAX_ROWS` rows (`413`), bodies larger than
`API_MAX_BODY_BYTES` are refused before parsing (`413`), and each caller address may
make `API_RATE_LIMIT_PER_MINUTE` calls per minute (`429` with `Retry-After`). The
limiter is in memory, so with several workers the limit applies per process.

### Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/` | none | Returns `{"status": "online", "model_loaded": <bool>}` |
| `GET` | `/health/live` | none | Liveness probe; returns `{"status": "alive"}` |
| `GET` | `/health/ready` | none | Readiness probe; `200` with model name when the API key is configured and a model is loaded, otherwise `503` with a detail object (`has_api_key`, `model_loaded`) |
| `POST` | `/predict` | `x-api-key` header | Accepts `{"data": [ {row}, ... ]}`, transforms rows through the processor, predicts, inverse-transforms classifier labels when available, logs the call to telemetry, and returns `{"predictions": [...]}`. Errors: `400` for an empty payload or malformed rows, `413` too many rows or too large, `429` rate limited, `503` when no model is available, `500` (generic message; details go to the server log) on unexpected failures. |
| `GET` | `/metrics` | `x-api-key` header | Prometheus text format: `automlops_api_requests_total{route,status}`, `automlops_api_request_seconds` (histogram per route), `automlops_api_predicted_rows_total`, `automlops_api_model_loaded`. |
| `GET` | `/models` | `x-api-key` header | `{"active": <file or null>, "available": [<.pkl files, newest first>]}` |
| `POST` | `/models/reload` | `x-api-key` header | Query parameter `model` (a `.pkl` file name from `/models`); without it, loads the newest. `400` for a name containing a path, `404` when nothing matches. |

### Example: scoring a prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "x-api-key: $API_SECRET_KEY" \
  -d '{
    "data": [
      {"crim": 0.00632, "zn": 18.0, "indus": 2.31, "rooms": 6.575, "price": 24.0}
    ]
  }'
```

Response:

```json
{"predictions": [24.1]}
```

Rows must match the columns the winning pipeline was trained on (the
processor expects raw, pre-transformation features, including the target
column layout used at training time).

### Example: reading metrics

```bash
curl -H "x-api-key: $API_SECRET_KEY" http://localhost:8000/metrics
```

`/metrics` is protected like `/predict`. Prometheus cannot send a custom `x-api-key`
header natively, so scrape through a reverse proxy that adds it, or from a small
sidecar script.

---

## 9. Testing

Test configuration lives in `pyproject.toml` (`[tool.pytest.ini_options]`,
`[tool.coverage.run]`). Run the suite with:

```bash
pytest                                   # unit and interface tests
pytest -m engine                         # trains and serves every external engine (slow)
pytest --cov --cov-report=term-missing   # with coverage (pytest-cov)
ruff check .                             # correctness lint, same as the CI lint job
```

`tests/conftest.py` provides an autouse fixture that redirects MLflow to a
temporary `file:///` store for every test, keeping the real
`sqlite:///mlflow.db` untouched. Tests that import the API need
`API_SECRET_KEY` (the API tests set it themselves).

The tests marked `engine` are left out of a plain `pytest` run. They train a real model for every
row of the engine catalog, reload it from MLflow and predict with it. They skip the engines that
are not installed, need Java for H2O, and download pretrained models for AutoGluon.

### Test coverage by file

| Test file | Coverage |
|---|---|
| `test_core.py` | processor, AutoMLTrainer classification/regression, DriftDetector, save/load_pipeline |
| `test_classical.py` | classical model zoo, supervised dimensionality reduction |
| `test_model_pillars.py` | 5-pillars profile, model card, GLM Poisson/Gamma, survival, uplift |
| `test_new_tasks.py` | forecast classification, time-series clustering, density estimation, extended anomaly detectors |
| `test_task_type_regressions.py` | train() + evaluate() per task type, band calibration, search-space keys |
| `test_pytorch_forecast.py` | LSTM/TCN regressors |
| `test_rl.py` | RLTrainer init/train/save/load/evaluate, environments, wrappers |
| `test_orchestrator.py` | classical submission + RL training via orchestrator |
| `test_job_manager.py` | TrainingJobManager lifecycle |
| `test_api.py` | `/health/live`, API-key enforcement, predict + SQLite telemetry |
| `test_api_hardening.py` | row and body caps, rate limit, `/metrics`, `/models` and reload (path traversal), error text not leaked, telemetry purge |
| `test_serving_export.py` | API bundle export (zip, generated code, unsafe references), the local service launcher, ONNX export |
| `test_data_lake.py` | save/load/delete + path-traversal rejection |
| `test_drift.py` | numeric/categorical drift signals, high-cardinality skip, threshold |
| `test_drift_monitor.py` | scheduled drift check: shifted vs stable feeds, minimum rows, alert log and webhook |
| `test_mlflow_tracking.py` | `register_model_from_run` artifact resolution |
| `test_stability_integration.py` | StabilityAnalyzer |
| `test_explainers.py` | SHAP explainer branches and value shapes |
| `test_card.py` | model card generation |
| `test_notebook_generation.py` | whitebox notebook cells are valid Python and the notebook runs end to end |
| `test_vision_contract.py` | vision input guards, orchestrator errors, UI offers every trainable task, backbone registry, detection re-heading |
| `test_vision_detection.py` | COCO dataset loading (ids, boxes, keypoints), collate, detection scoring and training |
| `test_streamlit_gui.py` | app imports / initialization through Streamlit's `AppTest` |
| `test_streamlit_sections.py` | every one of the 8 sections renders on a fresh session through `AppTest`; the router and the sidebar offer the same labels |
| `test_reflex_services.py` | asserts the legacy Reflex module is gone |
| `test_interface_simulation_unified.py` | unittest-based unified interface simulation |
| `test_external_support.py` | external engines without training: catalog, holdout metrics and fingerprint, input types, image archives, registry and API bundle, occlusion map, wizard, comparison tables, notebooks, jobs ending with the app |
| `test_recovered_options.py` | Excel uploads, settings of FLAML and H2O, no time limit, ONNX export and prediction, strict cross-validation, DFS features on new rows |
| `test_demo_app.py` | entry point and lock of the online demo |
| `test_external_engines.py` | marker `engine`: every catalog row trains, logs, reloads and predicts; every FLAML estimator offered trains alone; H2O search options; searches without a time limit; cancelling H2O ends its Java process |
| `test_vuln_exceptions.py` | the audit's tolerated advisories still match the locks, the caps behind them still exist, and both locks satisfy `pyproject.toml` |
| `test_docs_consistency.py` | versions, Python version, pinned packages, external engines, test/module/workflow lists, API routes, environment variables, RL environments and task types stated in the docs match the code |

---

## 10. CI/CD

### 10.1 `ci.yml` ("CI")

- **Triggers:** push and pull requests.
- **`lint` job:** Python 3.13, `pip install ruff`, `ruff check .` with the
  correctness rule set from `pyproject.toml`.
- **`test` job:** `ubuntu-latest`, 40-minute timeout; Python **3.13** with pip
  caching, a cache of `~/.cache/huggingface`, `pip install -r requirements.txt`,
  then `pytest --cov ... tests/` with `API_SECRET_KEY=ci-test-key`. The
  `coverage.xml` report is uploaded as an artifact (7 days).
- **`demo` job:** installs `demo/requirements.txt` and runs the interface, FLAML, ONNX and Data Lake
  tests without PyTorch.
- **`engines` job:** on pull requests and on pushes to `main` / `master`, with Java 17 and a
  90-minute timeout: `pytest -m engine`.
- **`audit` job:** `pip-audit` on `requirements.txt`, `requirements-lite.txt` and
  `demo/requirements.txt`, and
  `npm audit --audit-level=high`. An advisory that cannot be fixed is a row of
  `.github/vuln-exceptions.json` with its reason and what would remove it. A row stops applying
  when the pinned version changes.
- **`compose` job:** `docker compose config --quiet` validates `docker-compose.yml`.

### 10.2 `build-electron.yml` ("Build Desktop App")

- **Triggers:** pushes to `main` / `master` plus `workflow_dispatch`.
- **Matrix:** windows-latest, macos-latest, ubuntu-latest.
- **Steps:** Node.js 22 with npm cache, Python 3.13 with `uv`, `npm install` (retried three
  times), then `npm run dist -- --win` / `--mac` / `--linux` (`GH_TOKEN` provided on macOS).
- **Check:** the packaged Python has to import the packaged AutoML section.
- **Signing:** optional, through the `WIN_CSC_*` / `MAC_CSC_*` repository secrets
  (see 4.6); unsigned otherwise.
- **Artifacts:** uploads `dist/*.exe`, `dist/*.dmg`, or `dist/*.AppImage`
  named `automlops-studio-<os>` with 3-day retention.

### 10.3 `release.yml` ("Release")

- **Triggers:** a pushed `v*` tag, or manual dispatch with a tag (created on the
  selected ref if missing).
- **Steps:** resolve and validate the tag name (inputs pass through environment
  variables, never interpolated into scripts), build the same three installers
  with the same optional signing secrets, and publish a GitHub Release with notes
  generated from `git log`.
- The installers bring their own Python (see 4.6). The workflow fails if one of them exceeds
  the 2 GiB GitHub accepts for a release file.

### 10.4 `security-bump.yml` ("Security bump")

- **Triggers:** Mondays and Thursdays, or manual dispatch.
- **Steps:** `python scripts/update_locks.py --fix-audit`, then a pull request with the pins that
  moved and the packages still exposed. It never merges.
- Opening the pull request requires the repository setting *Allow GitHub Actions to create and
  approve pull requests*. GitHub does not start CI on a pull request opened this way: close and
  reopen it.

---

## 11. Deployment

### 11.1 Docker (single image)

The root `Dockerfile`:

- Base image `python:3.13-slim`.
- Installs system packages `build-essential`, `libgomp1`, `libgl1`,
  `libglib2.0-0`, `curl`, and `default-jre-headless` (for H2O).
- Installs `requirements.txt`, or the file given in the `REQUIREMENTS` build argument, runs as a non-root user (uid/gid 1000), and
  creates `mlruns/`, `data_lake/`, and `models/`.
- `EXPOSE 7860`; CMD runs Streamlit on port 7860 (Hugging Face Spaces
  convention). A `HEALTHCHECK` probes `/_stcore/health`.

```bash
docker build -t automlops-studio .
docker run -p 7860:7860 --env-file .env automlops-studio

# smaller image, without AutoGluon, H2O and Lale
docker build --build-arg REQUIREMENTS=requirements-lite.txt -t automlops-studio:lite .
```

### 11.2 Docker Compose

See [Section 4.4](#44-docker-compose-stack) for the full service table
(api on 8000, dashboard on 8501, MLflow UI on 5000).

### 11.3 Hugging Face Spaces

Push the repository to a Space configured with the Docker SDK. The
Dockerfile's port 7860 entrypoint matches the Spaces convention, so the GUI
becomes publicly available at the Space URL (note the public Space sleeps
after inactivity).

### 11.4 Hugging Face Hub model deployment (from the GUI)

The Registry & Deploy section calls `deploy_to_huggingface(model_path,
repo_id, token, private, model_card_data, engine)` from `src/deploy/hf_deploy.py`,
which creates the Hub repository, uploads the model files, and generates a
model card.

### 11.5 Standalone API bundle export

`export_model_api(model_name, version)` (Registry & Deploy section) pulls a
registered model from MLflow and produces a zip containing:

- a standalone FastAPI serving app,
- a `requirements.txt`,
- a `Dockerfile` (base `python:3.13-slim`, port 8000).

Unzip the bundle and run it independently of the Studio. The bundle's service is
simpler than `api.py`: it has `/health` and `/predict` but not the API key, rate
limit or metrics, so put it behind your own gateway if it is exposed.

### 11.6 Online demo on Streamlit Cloud

`demo/streamlit_app.py` runs the same app, and Streamlit Cloud installs the `requirements.txt` next
to the file it runs. `demo/requirements.txt` has the Studio's scikit-learn, boosting and statistics
models and FLAML. Vision, Transformers and reinforcement learning need PyTorch and are not
available there; AutoGluon, H2O and Lale are left out as well.

To deploy it, create an app with this repository, branch `main`, main file
`demo/streamlit_app.py` and, under *Advanced settings*, **Python 3.13**. An app that already exists
with another Python version has to be deleted and created again; its address can be reused.

---

## 12. Troubleshooting & Known Limitations

### 12.1 Common issues

| Symptom | Cause | Resolution |
|---|---|---|
| API fails to start with `RuntimeError: Missing required environment variable API_SECRET_KEY` | `API_SECRET_KEY` is unset | Create `.env` from `.env.example` and set `API_SECRET_KEY` before starting `api.py` |
| `/predict` returns `503 No model loaded. Train a model first.` | No `.pkl` pipeline in `models/` | Train and save a pipeline first (joblib `.pkl` in `models/`), then `POST /models/reload` |
| `/predict` returns `429` | More than `API_RATE_LIMIT_PER_MINUTE` calls from one address | Wait `Retry-After` seconds, batch rows into fewer calls, or raise the limit |
| `/predict` returns `413` | More than `API_MAX_ROWS` rows or a body over `API_MAX_BODY_BYTES` | Split the request or raise the limits |
| `/health/ready` returns `503` | Missing API key or no model loaded | Check the detail object's `has_api_key` / `model_loaded` flags |
| `mlflow ui` shows no experiments | Launched without the backend store URI | Use `mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root mlruns --port 5000` |
| LunarLander / BipedalWalker missing from the RL environment list | Box2D is not installed | `pip install box2d` (needs a C++ toolchain and SWIG where no wheel exists) |
| Very slow / huge install | `requirements.txt` has every engine and PyTorch | Expected; allow several GB of disk and a stable connection, or use `requirements-lite.txt` |
| An engine is missing from the wizard | It is not installed, or H2O found no Java | The wizard shows the reason under the engine list; install the extra or a Java runtime and restart the app |
| An H2O model does not load in the API bundle | No Java on the machine that serves it | Install a Java runtime, or use the bundle's Dockerfile, which includes one |
| Electron window shows the error page | Python or Streamlit not available, or the server did not answer in time | Read the reason on the page. Installed app: install it again. Source code: install `requirements.txt` into `venv/` or set `AUTOMLOPS_PYTHON` |
| `git` says `detected dubious ownership` | The folder belongs to another Windows user | `git config --global --add safe.directory <path>` |

### 12.2 Known limitations

- **Heavy dependency footprint:** the frozen requirements include PyTorch,
  transformers, and the full ML stack; installation is several gigabytes.
- **Unused environment variables:** `LOG_LEVEL`, `MODEL_REGISTRY_PATH` and
  `DATA_LAKE_PATH` are not consumed by any code; the paths are hardcoded
  (`models/`, `./data_lake`).
- **`pytorch_forecast.py` naming:** the module does not depend on the
  pytorch-forecasting library; it implements custom PyTorch LSTM/TCN
  forecasters.
- **Association rules:** implemented as a custom pairwise rule miner
  (support/confidence/lift), not Apriori/FP-Growth.
- **Detection metrics:** object detection and pose report precision / recall / F1 at a
  single IoU of 0.5 (and PCK), not COCO mAP.
- **Desktop installers** carry the Studio's engine and FLAML only, and are unsigned unless
  signing secrets are configured (see 4.6).
- **Registered models of the Studio's own engine hold the estimator only.** They expect the
  features already preprocessed, so the What-If page, the inference playground and the exported
  API need the transformed columns, not the original ones. Models of external engines take the
  original columns.
- **Cross-origin access:** `.streamlit/config.toml` sets `enableCORS = false`, so Streamlit accepts
  connections from pages of other sites. The desktop app turns the check back on. Do the same
  (`--server.enableCORS true`) when you run the app on a machine where you also browse the web.
- **Validation during tuning shares the preprocessing** of the whole training split, unless *Strict
  CV* is on (K-Fold and Stratified K-Fold; classification, regression and multi-output regression).
  It refits scaling, imputation, encoding, text vectorization and DFS in every fold. Transformers
  do their own preprocessing and are not affected. The test score is free of leakage either way.
- **External engines** have their own limits, listed in [6.1](#61-external-automl-engines).
- **Known advisories without a fix here:** `.github/vuln-exceptions.json` lists them. In 6.0.0 they
  are Pillow 12.3.0 (AutoGluon does not accept 13) and H2O 3.46.0.12 (no fixed release) in
  `requirements.txt`, and setuptools 81 (Featuretools and AutoGluon need `pkg_resources`) in both
  locks.
- **Rate limiting is in memory**, per process; use a gateway for multi-worker
  deployments. The exported API bundle has no authentication.
- **`AutoMLTrainer` and the AutoML wizard are still large modules** (`classical.py`
  about 3,500 lines, `sections/automl.py` about 1,900); splitting them further would
  need the shared wizard state and trainer internals to be separated first.
- **Ruff only enforces correctness rules** (syntax errors, undefined or shadowed
  names, redefinitions, malformed literals). Unused imports and variables, bare
  `except` clauses and style are not checked, and a number of them exist in the code.
- **This documentation is checked mechanically only for the facts listed at the
  top**; prose descriptions can still go stale.

---

*Developed by Pedro Morato Lahoz. Licensed under the MIT License.*
