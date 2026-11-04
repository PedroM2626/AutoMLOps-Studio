# 🚀 AutoMLOps Studio

### Comprehensive Automated Machine Learning & MLOps Platform

[![Version](https://img.shields.io/badge/Version-5.12.0-blue)](https://github.com/PedroM2626/AutoMLOps-Studio)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://automlops-studio.streamlit.app/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![MLflow](https://img.shields.io/badge/MLflow-Integrated-0194E2?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)

**AutoMLOps Studio** is an end-to-end educational and practical platform designed to simplify the Machine Learning lifecycle. Developed **by a student, for students**, the project provides an intuitive interface to explore everything from data ingestion to production model monitoring, applying the best MLOps principles at every stage.

**🔗 Live Demo:** the platform is deployed on [Streamlit Cloud](https://automlops-studio.streamlit.app/).

> 📖 For the full in-depth documentation, see [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md). Release notes are in [`CHANGELOG.md`](CHANGELOG.md).

---

## 🎯 Objective & Problem Statement

Learning MLOps often requires dealing with complex infrastructures before even understanding the core concepts. This project solves that by centralizing:
- **Unified Workflow**: A clear journey from data upload to deployment across multiple domains (Tabular, Vision, Reinforcement Learning).
- **Visual Experimentation**: Visualize the impact of hyperparameters and architectures in real-time.
- **Production Concepts**: Learn about Data Drift, Model Serving, and Performance Monitoring without the need to configure complex servers.
- **Autonomy**: Train models with automatic tracking of parameters, metrics, models, and dependencies using MLflow.

---

## 🧠 Educational Concepts Built-In

Since AutoMLOps Studio is built for learning, it natively enforces and exposes industry-standard MLOps practices:

### 1. The Tri-Split Rule (Train / Validation / Test)
One of the most confusing concepts for beginners is why data needs to be split multiple times. AutoMLOps enforces a strict, professional evaluation pipeline:
- **Train Split**: The "textbook" the model uses to learn patterns.
- **Validation Split**: The "practice exam". During AutoML, the system tests thousands of hyperparameter combinations and evaluates them here. Since the model is *tuned* based on this score, the result is artificially optimistic.
- **Test Split (Global Holdout)**: The "final exam". This data is isolated entirely at the beginning of the pipeline. The model only sees it **once**, at the very end, providing an unbiased, real-world performance metric free of Data Leakage.

### 2. Preventing Data Leakage
The platform strictly handles preprocessing (like scaling, imputation, or SMOTE) inside Scikit-Learn pipelines. This ensures that transformations are fitted *only* on training data and applied safely to validation/test sets, preventing future information from leaking into the training phase.

### 3. Model Telemetry & Data Drift
Models degrade over time. By serving the model via the FastAPI endpoint, all incoming predictions and inputs are logged to a SQLite telemetry store. The system uses these logs to simulate and detect **Data Drift**, showing students what happens when real-world distributions shift away from the original training data.

---

## 🌟 Key Features

### 1. 🖥️ A Unified GUI with 8 Sections
The interface is a single Streamlit application (`app.py` routes to one module per section in `src/ui/sections/`) organized into 8 navigable sections:
**Overview**, **Data**, **AutoML**, **Reinforcement Learning**, **Experiments**, **Registry & Deploy**, **Monitoring**, and **What-If Simulator**.

### 2. 🤖 Multi-Domain Machine Learning
- **Tabular Data**: An Optuna-driven AutoML engine covering Classification, Regression (including NLP regression via fine-tuned Transformers, **Multi-Output / Multivariate Regression**, and **Quantile Regression with a calibrated prediction interval**), Forecasting (including LSTM/TCN deep models), **Forecast Classification**, Survival Analysis, Uplift Modeling, Clustering, **Time-Series Clustering**, Anomaly Detection (**11 detectors**), **Density Estimation**, Ranking, Multi-Label & Multi-Task, Association Rules, and Dimensionality Reduction — with presets, early stopping, and time budgets.
  > Survival Analysis expects **two target columns** (duration, event flag) and Uplift Modeling expects **two** as well (treatment, outcome); both are selected in the wizard as a multi-column target. Dimensionality Reduction is fitted against a label so that PCA, TruncatedSVD, LDA, NCA and PLS all stay trainable.
- **Customizable Preprocessing**: Choose the numeric scaler (Automatic/Standard, None, MinMax, Robust, MaxAbs, Quantile, Power/Yeo-Johnson), the imputation strategy (median, mean, most frequent, constant), the categorical encoding mode (automatic, One-Hot only, Ordinal only) with a configurable cardinality threshold, and optional Winsorization (quantile clipping) of outliers. Scaling can also be **overridden per model** in the Model Selection step. For text columns, the **NLP Text Preprocessing** panel lets you choose the vectorizer — **TF-IDF, Bag-of-Words (counts), Binary Bag-of-Words, Feature Hashing, Contextual Embeddings (Sentence-Transformers) or raw-text passthrough** — plus cleaning mode (standard / god mode / none), n-gram range, vocabulary size, stop-word removal with language selection, and sublinear TF scaling.
- **Computer Vision**: Train models for Image Classification, Image Multi-Label, Semantic Segmentation (DeepLabV3), Image Anomaly Detection, **Object Detection** (Faster R-CNN) and **Pose Estimation** (Keypoint R-CNN). The classification tasks have selectable backbones (ResNet, MobileNetV2, EfficientNet, DenseNet, VGG). Detection and pose train from a COCO JSON (images + annotations; keypoints for pose) and report precision, recall and F1 at IoU 0.5 (plus PCK for pose).
- **Reinforcement Learning**: A complete module for training agents with **PPO, DQN, A2C, SAC, and TD3** (stable-baselines3) on 8 Gymnasium environments — CartPole, MountainCar, MountainCarContinuous, Pendulum and Acrobot, plus LunarLander-v3 and BipedalWalker (normal and Hardcore) when the optional Box2D engine is installed — **offline RL via d3rlpy**, custom Gymnasium environment upload, training wrappers, Optuna hyperparameter tuning, and live reward visualization.

### 3. 🧪 Experiments & MLOps Integration
- **MLflow Tracking**: Every experiment run is automatically tracked — configurations, hyperparameters, metrics, and model artifacts (including `rl_config.json`/`rl_config.yaml` for RL runs). Optional remote tracking via DagsHub.
- **Job Manager**: Background training jobs run in separate subprocesses with pause/resume/cancel control, so heavy training never locks the UI.
- **Data Lake**: A versioned, filesystem-backed catalog for datasets and RL agent trajectories (states, actions, rewards, terminal signals).
- **SHAP Explainability**: Model explanations generated via SHAP for trained pipelines.
- **Whitebox Notebook Generation**: The winning AutoML pipeline is automatically exported as a reproducible Jupyter notebook (logged to MLflow as an artifact).
- **5 Pillars of ML**: Every model receives an anatomical profile across the 5 Pillars (see below).

### 4. 📡 Serving, Monitoring & Deployment
- **FastAPI Serving**: API (`api.py`) for real-time inference, protected by an API key (`x-api-key` header, constant-time comparison), with liveness/readiness probes, a per-caller rate limit, row-count and body-size caps, Prometheus metrics (`/metrics`), and endpoints to list and hot-switch the served model (`/models`, `/models/reload`).
- **Live Telemetry**: Every `/predict` call is logged to a SQLite telemetry database (with configurable retention) for drift and performance analysis.
- **Drift Monitoring**: Statistical drift detection (KS test for numeric features, chi-squared for categorical) in the Data and Monitoring pages, plus a **scheduled drift check** (`python -m src.core.drift_monitor`) that appends alerts to a JSONL file and can POST them to a webhook.
- **What-If Simulator**: Interactively test models against hypothetical inputs.
- **Deployment Options**: Push models to the Hugging Face Hub, or export a standalone API bundle (FastAPI app + requirements + Dockerfile) as a zip.

---

## 📋 Supported Task Types & Business Objectives

**AutoMLOps Studio** adopts the formal taxonomy from the **Machine Learning Mind Map**, distinguishing between:
1. **Genuine Task Types (Output Structure)**: Strictly defined by the mathematical format of the generated target data (e.g., discrete class label, continuous scalar value, time-to-event pair \((T, E)\), counterfactual vector).
2. **Business Objectives / Applications (Cross-Paradigm)**: Operational business needs that can be addressed through multiple statistical paradigms and different underlying models.

> **Practical Example - Anomaly Detection (`anomaly_detection`)**: It is a **Business Objective**, not a rigid *Task Type*. The platform supports solving it through multiple mathematical avenues across tabular, time-series, and NLP data (11 built-in detectors, plus supervised classification when labels exist):
> - **Spatial Isolation:** `IsolationForest` (random feature splits).
> - **Local Density:** `LocalOutlierFactor` (\(k\)-NN density comparison).
> - **Gaussian Statistical Envelope:** `EllipticEnvelope` (Mahalanobis Distance).
> - **Support Boundary:** `OneClassSVM` (Support hyperplane in Hilbert space).
> - **Statistical Tests:** `zscore_detector` (classic Z-Score) and `modified_zscore` (robust Median/MAD).
> - **Correlation-Aware Distance:** `mahalanobis` (empirical or robust MCD covariance).
> - **Histogram Density:** `hbos` (Histogram-Based Outlier Score).
> - **Distance-Based:** `knn_outlier` (average distance to \(k\) nearest neighbors).
> - **Subspace Reconstruction:** `pca_residual` (PCA reconstruction error).
> - **Temporal Residuals:** `rolling_residual` (rolling-median baseline + MAD) for time series.
> - **Supervised Classification:** Via `classification` when historical anomaly labels exist (\(y \in \{0, 1\}\)); when labels are provided to the detectors, semi-supervised F1 scoring is used during optimization.

| Modality | Type / Objective | Classification | Brief Description | Main Metrics |
|---|---|---|---|---|
| **Tabular** | `classification` | **Task Type** | Predict a discrete class label (Binary or Multiclass). Also covers **Time-Series Classification** when Sequential data is enabled (chronological splits + TimeSeriesSplit validation). | `accuracy`, `f1`, `precision`, `recall`, `roc_auc` |
| **Tabular** | `regression` | **Task Type** | Predict a continuous numeric target (Gaussian, Poisson, Gamma GLMs). Supports **NLP regression** via fine-tuned Transformers (BERT/DistilBERT regression heads) on text columns. | `r2`, `rmse`, `mae`, `poisson_deviance`, `gamma_deviance` |
| **Tabular** | `multi_regression` | **Task Type** | **Multi-Output (Multivariate) Regression**: predict several continuous targets simultaneously — the full regression catalog wrapped with `MultiOutputRegressor`, with averaged and per-output metrics. | `r2`, `rmse`, `mae`, `mape` |
| **Tabular** | `survival_analysis` | **Task Type** | Predict time-to-event with right-censoring \((T, E)\). | `c_index` (Concordance Index) |
| **Tabular** | `uplift_modeling` | **Task Type** | Estimate Individual Treatment Effect (ITE / Causal Inference) via S/T-Learners. | `qini_score` / AUUC |
| **Tabular** | `forecast` | **Objective** | Predict future values from historical temporal data (Lags, Rolling, PyTorch LSTM/TCN). | `r2`, `rmse`, `mae`, `mape` |
| **Tabular** | `forecast_classification` | **Task Type** | Predict the future **class/state** of a sequence (e.g. up/down, regime change) using lag features derived from the categorical target and chronological validation. | `accuracy`, `f1`, `precision`, `recall`, `roc_auc` |
| **Tabular** | `anomaly_detection` | **Objective** | Detect outliers or rare abnormal patterns with 11 detectors: IsolationForest, LOF, EllipticEnvelope, OneClassSVM, Z-Score, Modified Z-Score (MAD), Mahalanobis, HBOS, KNN distance, PCA residual, and Rolling Residual (time series). | `decision_score`, `f1` |
| **Tabular** | `clustering` | **Task Type** | Group samples by similarity without labels. | `silhouette` |
| **Tabular** | `ts_clustering` | **Task Type** | **Time-Series Clustering**: segments a series into sliding windows (configurable size/step), extracts summary features (mean, std, min, max, median, skew, trend) and clusters temporal regimes with the standard clustering algorithms. | `silhouette` |
| **Tabular** | `density_estimation` | **Task Type** | Model the probability density of the data via Kernel Density Estimation, Gaussian Mixture models, or Histograms. Works on tabular, time-series, and vectorized text (latent SVD projection for high-dimensional NLP features). | `log_likelihood` |
| **Tabular** | `ranking` | **Task Type** | Score items for ordered relevance. | `ndcg` |
| **Tabular** | `multi_label` | **Task Type** | Predict multiple labels per row (multi-target). | `f1_micro`, `subset_accuracy` |
| **Tabular** | `multi_task` | **Task Type** | Predict multiple disparate classification targets concurrently. | `f1_micro`, `subset_accuracy` |
| **Tabular** | `association_rules` | **Task Type** | Discover co-occurrence rules via a custom pairwise rule miner (support / confidence / lift). | `rule_score`, `lift` |
| **Tabular** | `dimensionality_reduction` | **Task Type** | Reduce feature space (PCA, TruncatedSVD, LDA, NCA, PLS). | explained variance / reconstruction |
| **Computer Vision** | `image_classification` | **Task Type** | Assign one class to each image. | `val_acc`, `val_loss` |
| **Computer Vision** | `image_multi_label` | **Task Type** | Assign multiple labels to each image. | `val_acc`, `val_loss` |
| **Computer Vision** | `image_segmentation` | **Task Type** | Pixel-wise semantic segmentation. | `val_score`, `val_loss` |
| **Computer Vision** | `object_detection` | **Task Type** | Detect objects and bounding boxes (Faster R-CNN, COCO JSON). | `precision`, `recall`, `f1` @ IoU 0.5 |
| **Computer Vision** | `pose_estimation` | **Task Type** | Estimate keypoints/body joints (Keypoint R-CNN, COCO keypoints JSON). | `pck`, `f1` @ IoU 0.5 |
| **Reinforcement Learning** | `rl_agent` | **Task Type** | Train an agent to maximize reward via PPO, DQN, A2C, SAC, or TD3. | `episode_reward`, `mean_reward` |

---

## 🏛️ Architecture: The 5 Pillars of ML

Every model trained in **AutoMLOps Studio** undergoes an anatomical profile analysis based on the **5 Pillars of ML**:
1. **Pillar 1 (Structure / Skeleton)**: White-box (Linear/Tree/GLM) vs Black-box (Ensemble/Neural Nets).
2. **Pillar 2 (Signal Source)**: Supervised (SL), GLM (Poisson/Gamma), Censored (Survival), Counterfactual (Uplift), Reward (RL), Self-Supervised.
3. **Pillar 3 (Criterion / Loss & Assumed Distribution)**: Mathematical loss derived from the distribution family (Gaussian, Bernoulli, Poisson, Gamma, Cox Likelihood, Qini).
4. **Pillar 4 (Regularization)**: Explicit (L1, L2, ElasticNet, tree max depth) vs Implicit (SGD optimizer bias).
5. **Pillar 5 (Optimizer Engine)**: L-BFGS, Adam, SGD, Optuna TPE, Tree Splitter.

---

## 🆕 What's New (Recent)

Release notes live in [`CHANGELOG.md`](CHANGELOG.md). Highlights of **5.12.0**:

- **Object Detection and Pose Estimation** train from COCO archives and are offered in the Vision Studio.
- **Hardened serving API**: rate limit, request caps, Prometheus metrics, model listing/reload, telemetry retention.
- **Scheduled drift alerts** (`python -m src.core.drift_monitor`).
- **Modular code base**: the former single-file GUI is now `src/ui/` (theme, sidebar, one module per section) and the classical engine's custom estimators live in `src/engines/estimators.py`.
- **Tooling**: `pyproject.toml` (dependency extras, pytest, coverage, ruff), lint and coverage in CI, and tests that fail when the documentation drifts from the code.

Earlier highlights:

- **Forecast Classification (`forecast_classification`)**: Predict future classes/states of sequences (e.g. up/down movement, regime labels) — the full classification model catalog with lag features derived from the categorical target, chronological holdouts, and TimeSeriesSplit validation.
- **Time-Series Classification**: Enabling *Sequential* data on a `classification` task now automatically applies chronological splits and temporal cross-validation.
- **TS Clustering (`ts_clustering`)**: Window-based time-series clustering — configurable window size/step, 7 summary features per series (mean, std, min, max, median, skew, trend), clustered with K-Means, DBSCAN, GMM, and friends.
- **Density Estimation (`density_estimation`)**: KDE, Gaussian Mixture, and Histogram density models optimized by held-out log-likelihood — for tabular data, time series, and NLP (TF-IDF features are projected to a compact latent space automatically).
- **Extended Anomaly Detection**: 11 detectors now available, with semi-supervised F1 optimization when labels exist.
- **NLP Regression**: Regression targets on text data via fine-tuned Transformer heads (BERT / DistilBERT `-reg` variants).
- **Multi-Output Regression (`multi_regression`)**: Predict multiple continuous targets at once — every regressor in the catalog is automatically wrapped with sklearn's `MultiOutputRegressor`; reports averaged `r2`/`rmse`/`mae`/`mape` plus a per-output R² breakdown.
- **Preprocessing Customization**: User-selectable scaling, imputation strategy, categorical encoding mode, one-hot cardinality threshold, and Winsorization — plus **per-model scaling overrides** in the Model Selection step.
- **NLP Preprocessing Customization**: Selectable text vectorization (TF-IDF, Bag-of-Words, Binary Bag-of-Words, Feature Hashing, Sentence-Transformer embeddings, raw passthrough) with cleaning modes, n-gram ranges, vocabulary size control, multilingual stop-word removal, and sublinear TF scaling.
- **Temporal & Text Characteristics**: Tabular datasets support "Contains Temporal Data" (automatic chronological validation splits plus lag/rolling-window features) and "Contains Text / NLP Data".
- **Forecast Task Type**: A dedicated forecasting engine (including LSTM and TCN models implemented in pure PyTorch).
- **Multi-Task Classification**: Predict multiple target columns concurrently; the interface orchestrates separate training runs per target when needed.
- **Semi-Supervised Learning**: Self-Training classification for targets containing unlabeled samples (`-1` or `NaN`), wrapping base classifiers in a `SelfTrainingClassifier`.

---

## 📂 Project Structure

```
AutoMLOps-Studio/
├── app.py                  # Streamlit entry point: page setup, state, section router
├── api.py                  # FastAPI model-serving API (API key, rate limit, metrics, telemetry)
├── automl_engine.py        # Compatibility facade re-exporting engines for api.py / tests
├── debug_manager.py        # Manual debug script exercising the Job Manager
├── electron-main.js        # Electron desktop wrapper (spawns Streamlit, embeds it)
├── electron-preload.js     # Electron preload (exposes desktop API via contextBridge)
├── error_loading.html      # Page shown by the desktop app when the server cannot start
├── src/
│   ├── ui/                 # Streamlit UI: theme, sidebar, shared components,
│   │   └── sections/       #   and one module per navigation section
│   ├── core/               # Data processor, orchestrator, data lake, drift, drift monitor,
│   │                       #   API-bundle exporter, whitebox notebook generator
│   ├── engines/            # Classical AutoML (+ estimators, metrics, model_info), computer
│   │                       #   vision, reinforcement learning, stability, PyTorch forecasters
│   ├── tracking/           # Job Manager (subprocess workers), MLflow tracking, telemetry
│   ├── deploy/             # Hugging Face Hub deployment helpers
│   └── utils/              # SHAP explainers, 5-Pillars profiles, model cards
├── tests/                  # pytest suite (run with `pytest`)
├── docs/DOCUMENTATION.md   # Full technical reference
├── CHANGELOG.md            # Release notes
├── pyproject.toml          # Dependency extras, pytest / coverage / ruff configuration
├── requirements.txt        # Frozen, tested dependency lock
├── assets/icon.png         # Desktop app icon
├── .github/workflows/      # ci.yml, build-electron.yml, release.yml
├── .devcontainer/          # Python 3.13 dev container (Codespaces friendly)
├── .streamlit/config.toml  # Streamlit server config (headless, port 8501)
├── Dockerfile              # Python 3.13-slim image serving the app on port 7860
└── docker-compose.yml      # 3-service stack: api, dashboard, mlflow
```

Runtime folders created on first use (all git-ignored): `data_lake/` (datasets, RL trajectories, telemetry DB), `mlruns/` + `mlflow.db` (MLflow), `models/` (saved pipelines / RL agents).

---

## ⚙️ Setup

The platform targets **Python 3.13** (the Dockerfile, CI and the dev container all use it). The dependency set is heavy (PyTorch and friends — several GB), so installation may take a while.

1. **Install the dependencies** into a virtual environment (the desktop app also looks for `venv/`):
```bash
python -m venv venv
venv\Scripts\activate          # Windows (use `source venv/bin/activate` on Linux/macOS)
pip install -r requirements.txt
```
`requirements.txt` is the frozen, tested lock. For a lighter install, `pyproject.toml` defines extras on top of the core: `pip install -e ".[vision]"`, `".[nlp]"`, `".[rl]"`, `".[box2d]"` (LunarLander / BipedalWalker; needs a C++ toolchain and SWIG where no wheel exists) and `".[dev]"`.

2. **Create your environment file** (mandatory for the serving API):
```bash
copy .env.example .env    # Windows (use `cp` on Linux/macOS)
```
Then edit `.env`. Variables actually used by the code:

| Variable | Required | Description |
|---|---|---|
| `API_SECRET_KEY` | **Yes** | Secret key for the serving API. `api.py` refuses to start without it; clients send it in the `x-api-key` header. |
| `MLFLOW_TRACKING_URI` | No | Defaults to `sqlite:///mlflow.db` (local SQLite backend with artifacts in `mlruns/`). |
| `MLFLOW_TRACKING_USERNAME` | No | Username for remote MLflow tracking (e.g. DagsHub). |
| `MLFLOW_TRACKING_PASSWORD` | No | Password/token for remote MLflow tracking. |
| `API_MAX_ROWS` | No | Most rows accepted by one `/predict` call (default 1000; larger requests get `413`). |
| `API_MAX_BODY_BYTES` | No | Largest request body accepted (default 5000000; larger ones get `413`). |
| `API_RATE_LIMIT_PER_MINUTE` | No | `/predict` calls per caller address per minute (default 120; beyond that `429` with `Retry-After`). |
| `TELEMETRY_RETENTION_DAYS` | No | Telemetry rows older than this are purged when the API starts (default 90). |
| `DRIFT_ALERT_WEBHOOK` | No | URL that `python -m src.core.drift_monitor` POSTs drift alerts to. |

> Note: `LOG_LEVEL`, `MODEL_REGISTRY_PATH`, and `DATA_LAKE_PATH` are not read by the code (the paths are `models/` and `./data_lake`); see [docs/DOCUMENTATION.md §3.3](docs/DOCUMENTATION.md#33-environment-configuration-env).

### 🐳 Dev Container (GitHub Codespaces friendly)

The repository ships a `.devcontainer/devcontainer.json` based on the Python 3.13 dev container image. It installs the project dependencies automatically on build and launches the Streamlit GUI on port 8501 when the container attaches, so opening the repo in GitHub Codespaces (or VS Code Dev Containers) yields a running app with no local setup.

---

## 🚀 How to Run

### 🐍 Local Streamlit Dashboard
```bash
python -m streamlit run app.py
```
Opens the GUI at `http://localhost:8501`.

### 📡 Serving API
```bash
python api.py
# or
uvicorn api:app --host 0.0.0.0 --port 8000
```
Serves the newest pipeline in `models/` at `http://localhost:8000`. Requires `API_SECRET_KEY` in `.env`. Endpoints: `/`, `/health/live`, `/health/ready`, `POST /predict`, and (API key required) `/metrics`, `/models`, `POST /models/reload`. Interactive docs are at `/docs`.

### 🔔 Scheduled drift check
```bash
python -m src.core.drift_monitor --dataset my_training_data --since-days 7
```
Compares the last week of serving telemetry with a Data Lake baseline. Exit code `0` = no drift, `2` = drift (alert appended to `data_lake/monitoring/alerts.jsonl` and POSTed to `--webhook` / `DRIFT_ALERT_WEBHOOK`), `3` = not enough data to decide. Run it from cron, Windows Task Scheduler or a CI schedule.

### 📊 MLflow UI (optional)
Because the tracking backend is SQLite, pass the backend store explicitly:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root mlruns --port 5000
```

### 🐳 Docker Compose (full stack)
```bash
docker compose up --build
```
Spins up three services, each with a health check. They read `.env` when it exists, and the `api` service needs `API_SECRET_KEY` from it to start:
- **Dashboard (Streamlit)**: `http://localhost:8501`
- **Serving API (FastAPI)**: `http://localhost:8000`
- **MLflow UI**: `http://localhost:5000`

### 🤗 Hugging Face Spaces
The project `Dockerfile` follows the HF Spaces convention: the container serves the Streamlit app on port **7860**, which is how the [live Space](https://huggingface.co/spaces/PedroM2626/AutoMLOps-Studio) is deployed. Pushing this repo to a Space (Docker SDK) is all that is required.

### 🖥️ Electron Desktop App
An Electron wrapper bundles the app as a native desktop application:
```bash
npm install
npm start        # runs the app inside Electron
npm run dist     # builds installers via electron-builder (NSIS / AppImage / DMG)
```
Installers for Windows, Linux, and macOS are produced automatically by CI (see below). They bundle the Electron shell and the app source, **not Python**. The app uses the interpreter in `AUTOMLOPS_PYTHON` if set, else `venv/` next to the app, else the system `python` / `python3`, and shows an explanatory error page if Streamlit cannot be imported. Installers are unsigned unless the signing secrets described in [docs §4.6](docs/DOCUMENTATION.md#46-electron-desktop-app) are configured.

---

## 🧪 Testing

The project ships with a pytest suite covering the engines, tracking, data lake, API, drift logic and the documentation itself (`tests/test_docs_consistency.py` fails when the versions, endpoints, environments, test files or modules named in the docs stop matching the code):
```bash
pytest                                  # whole suite
pytest --cov --cov-report=term-missing  # with coverage
ruff check .                            # correctness lint (same as CI)
```

---

## 🔁 CI/CD

Three GitHub Actions workflows keep the project healthy:
- **CI** (`ci.yml`): on every push/PR — a `lint` job (`ruff check .`), a `test` job (Python 3.13, `pytest` with coverage uploaded as an artifact, Hugging Face model cache) and a `compose` job that validates `docker-compose.yml`.
- **Build Desktop App** (`build-electron.yml`): on pushes to `main`/`master` (and manually) — builds Electron installers on Windows, macOS, and Ubuntu (Node.js 22) and uploads them as artifacts.
- **Release** (`release.yml`): on a `v*` tag push (and manually) — builds the same three installers and publishes them as a GitHub Release with notes taken from `git log`. The installers bundle the Electron shell and app source only; they launch `python -m streamlit run app.py`, so Python with `requirements.txt` installed must already be available.

---

## 📜 License

This project is released under the **MIT License** — see the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 **Pedro Morato Lahoz**.

---

**Developed by Pedro Morato Lahoz.**
