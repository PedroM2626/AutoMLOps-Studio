"""Imports and cached data fetchers shared by every UI module (star-imported)."""
from src.core.processor import AutoMLDataProcessor
from src.core.data_lake import DataLake
from src.engines.classical import AutoMLTrainer
from src.engines.reinforcement_learning import RLTrainer, get_available_rl_environments, STABLE_BASELINES_AVAILABLE, OfflineRLTrainer, D3RLPY_AVAILABLE
from src.core.orchestrator import AutoMLOrchestrator
from dotenv import load_dotenv
import os

load_dotenv()
# from src.engines.vision import CVAutoMLTrainer, get_cv_explanation # Migrated structure
import streamlit as st
import pandas as pd
import numpy as np
from src.tracking.mlflow import (
    register_model_from_run, get_registered_models, get_all_runs,
    get_model_details, load_registered_model, get_run_details
)
from src.utils.helpers import mask_tracking_uri, safe_upload_filename
from src.tracking.manager import TrainingJobManager, JobStatus
import shap
import joblib # type: ignore
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import io
from PIL import Image
import datetime
import json
import time
import plotly.express as px
import mlflow

# StreamlitLogHandler is replaced by TrainingJobManager queue-based logging.

# Caching heavy data fetch operations
@st.cache_data(ttl=300)
def get_cached_all_runs():
    return get_all_runs()

@st.cache_data(ttl=300)
def get_cached_registered_models():
    return get_registered_models()

@st.cache_data(ttl=60)
def get_cached_datasets():
    return DataLake("./data_lake").list_datasets()

@st.cache_data(ttl=60)
def get_cached_versions(dataset_name):
    return DataLake("./data_lake").list_versions(dataset_name)

@st.cache_data(ttl=300)
def get_cached_dataframe(dataset_name, version, nrows=None):
    return DataLake("./data_lake").load_version(dataset_name, version, nrows=nrows)

@st.cache_data(ttl=60)
def get_cached_run_details(run_id):
    return get_run_details(run_id)

datalake = DataLake()

# Repository root (this file is src/ui/common.py)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
