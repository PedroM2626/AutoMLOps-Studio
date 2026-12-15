import mlflow
import mlflow.sklearn
import numpy as np
import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
from src.utils.helpers import get_consumption_code

class MLFlowTracker:
    def __init__(self, experiment_name):
        self.experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)

    def log_experiment(self, params, metrics, model, model_name, artifacts=None, register=True, feature_names=None):
        with mlflow.start_run():
            mlflow.log_params(params)
            try:
                mlflow.log_metrics(metrics)
            except Exception as e:
                print(f"Warning: Failed to log metrics due to {e}")
            
            # Log model
            safe_artifact_path = model_name.replace(" ", "_").replace("-", "_").replace("__", "_")
            mlflow.set_tag("logged_model_artifact_path", safe_artifact_path)
            try:
                mlflow.sklearn.log_model(
                    model,
                    name=safe_artifact_path,
                    registered_model_name=model_name if register else None
                )
            except Exception as log_err:
                # MLflow 3.9+ serializes sklearn models through skops and now refuses models
                # whose types are untrusted or not top-level. Density, anomaly and association
                # rule estimators are exactly those, and dropping the trial used to fail the
                # whole Optuna study, so retry once with cloudpickle instead.
                if "skops" not in str(log_err).lower():
                    raise
                print(f"Warning: skops could not serialize {type(model).__name__}, retrying with cloudpickle: {log_err}")
                mlflow.sklearn.log_model(
                    model,
                    name=safe_artifact_path,
                    registered_model_name=model_name if register else None,
                    serialization_format="cloudpickle",
                )
            
            # Log artifacts (e.g., plots, dataset samples)
            if artifacts:
                for art_path in artifacts:
                    if os.path.exists(art_path):
                        mlflow.log_artifact(art_path)
            
            run_id = mlflow.active_run().info.run_id
            
            # Generate and log consumption code sample
            try:
                task_type = params.get('task_type', 'classification')
                code_sample = get_consumption_code(model_name, run_id, task_type, feature_names=feature_names)
                code_filename = f"consume_{safe_artifact_path}.py"
                with open(code_filename, "w", encoding="utf-8") as f:
                    f.write(code_sample)
                mlflow.log_artifact(code_filename)
                if os.path.exists(code_filename):
                    os.remove(code_filename)
            except Exception as e:
                print(f"Warning: Failed to log code sample: {e}")

            return run_id

def get_all_runs():
    """Returns all MLflow experiments (runs)."""
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        experiments = client.search_experiments()
        all_runs = []
        for exp in experiments:
            runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            if not runs.empty:
                # Normalize dtypes to avoid pandas concat issues with extension arrays.
                runs = runs.astype(object)
                runs['experiment_name'] = exp.name
                all_runs.append(runs)
        
        if all_runs:
            return pd.concat(all_runs, ignore_index=True)
        return pd.DataFrame()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error searching for runs in MLflow: {e}")
        return pd.DataFrame()

def get_model_registry():
    """List all registered models in MLFlow."""
    try:
        experiments = mlflow.search_experiments()
        runs = mlflow.search_runs(experiment_ids=[exp.experiment_id for exp in experiments])
        exp_map = {exp.experiment_id: exp.name for exp in experiments}
        if not runs.empty:
            runs['experiment_name'] = runs['experiment_id'].map(exp_map)
        return runs
    except Exception as e:
        print(f"Error fetching model registry: {e}")
        return pd.DataFrame()

def _resolve_logged_model_artifact_path(run_id: str) -> str:
    """Resolve model artifact path from tags or run artifacts."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    run = client.get_run(run_id)
    from_tag = run.data.tags.get("logged_model_artifact_path")
    if from_tag:
        return from_tag

    # Fallback: search for a folder containing MLmodel at first level.
    for artifact in client.list_artifacts(run_id):
        if artifact.is_dir:
            nested = client.list_artifacts(run_id, artifact.path)
            if any(item.path.endswith("MLmodel") for item in nested):
                return artifact.path

    return "model"


def logged_model_uri(run_id: str) -> str:
    """URI of the model a run logged, whatever name it was logged under."""
    return f"runs:/{run_id}/{_resolve_logged_model_artifact_path(run_id)}"


class ExternalEngineModel:
    """A registered external engine model behind the interface the app's pages call.

    `raw` is the MLflow pyfunc model. Rows are converted to the types its signature declares,
    so a CSV or a form can be passed as it is.
    """

    def __init__(self, raw):
        self.raw = raw
        self._engine_model = raw.unwrap_python_model()
        self.manifest = self._engine_model.manifest
        self.targets = self.manifest["targets"]
        if len(self.targets) == 1 and self.manifest.get("classes"):
            self.classes_ = np.array(self.manifest["classes"][self.targets[0]])
            self.predict_proba = self._predict_proba

    def _rows(self, data):
        from src.engines.external.runner import signature_frame

        schema = self.manifest["features"]
        names = [column["name"] for column in schema]
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=names)
        return signature_frame(frame, schema)

    def predict(self, data):
        return np.asarray(self.raw.predict(self._rows(data)))

    def _predict_proba(self, data):
        return np.asarray(self.raw.predict(self._rows(data), params={"probabilities": True}))


def register_model_from_run(run_id, model_name, artifact_path=None):
    """Register a model that was previously logged in a run."""
    try:
        resolved_artifact = artifact_path or _resolve_logged_model_artifact_path(run_id)
        model_uri = f"runs:/{run_id}/{resolved_artifact}"
        mlflow.register_model(model_uri, model_name)
        return True
    except Exception as e:
        print(f"Error registering model: {e}")
        return False

def get_registered_models():
    """List all models in the Model Registry."""
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        return client.search_registered_models()
    except Exception as e:
        print(f"Error fetching registered models: {e}")
        return []

def get_model_details(model_name, version=None):
    """Get details of a registered model version."""
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        
        if version is None:
            versions = client.search_model_versions(f"name='{model_name}'")
            if not versions:
                return None
            model_version = sorted(versions, key=lambda item: int(item.version), reverse=True)[0]
        else:
            model_version = client.get_model_version(model_name, version)
            
        run = client.get_run(model_version.run_id)
        
        details = {
            "name": model_name,
            "version": model_version.version,
            "run_id": model_version.run_id,
            "params": run.data.params,
            "metrics": run.data.metrics,
            "tags": run.data.tags,
            "creation_timestamp": model_version.creation_timestamp,
            "status": model_version.status,
            "description": model_version.description,
            "source": model_version.source
        }
        
        return details
    except Exception as e:
        print(f"Error fetching model details: {e}")
        return None

def log_pytorch_model(model, name="model"):
    """Log a torch model in a format this mlflow can write and read back.

    mlflow 3.16 defaults to pt2, which traces `forward()` on an example input - a Faster /
    Keypoint R-CNN takes a list of tensors and cannot be traced, so the call fails outright.
    Older releases pickle by default and have no such parameter at all, so it is only passed
    when the installed signature accepts it.
    """
    import inspect
    import mlflow.pytorch as mlflow_pytorch

    kwargs = {}
    if "serialization_format" in inspect.signature(mlflow_pytorch.log_model).parameters:
        kwargs["serialization_format"] = "pickle"
    return mlflow_pytorch.log_model(model, name=name, **kwargs)


def load_registered_model(model_name, version=None):
    """Load a registered model with the loader its artifact was actually logged with.

    The registry holds sklearn pipelines and PyTorch vision models side by side, and the
    sklearn loader rejects the latter ("Model does not have the sklearn flavor"), which left
    every vision page in the Model Registry holding a None.
    """
    try:
        if version:
            model_uri = f"models:/{model_name}/{version}"
        else:
            model_uri = f"models:/{model_name}/latest"

        flavors = mlflow.models.get_model_info(model_uri).flavors
        if "pytorch" in flavors:
            # Bound to a new name on purpose: a plain `import mlflow.pytorch` inside this
            # function would make `mlflow` local and break the lookup above it.
            import mlflow.pytorch as mlflow_pytorch
            return mlflow_pytorch.load_model(model_uri)
        if "sklearn" not in flavors and "python_function" in flavors:
            model = mlflow.pyfunc.load_model(model_uri)
            if (model.metadata.metadata or {}).get("external_engine"):
                return ExternalEngineModel(model)
            return model
        return mlflow.sklearn.load_model(model_uri)
    except Exception as e:
        print(f"Error loading registered model: {e}")
        return None

def get_run_details(run_id: str) -> dict:
    """
    Returns a rich dict of all MLflow data for a specific run_id.
    """
    if not run_id or run_id == "dummy_run_id":
        return {"error": "Preview mode (dummy run) or no run ID provided. Real tracking unavailable."}

    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        run = client.get_run(run_id)

        params = dict(run.data.params)
        metrics = dict(run.data.metrics)

        metric_history = {}
        for key in metrics:
            try:
                history = client.get_metric_history(run_id, key)
                metric_history[key] = [{"step": m.step, "value": m.value, "timestamp": m.timestamp} for m in history]
            except Exception:
                pass

        tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")}

        try:
            artifacts = [a.path for a in client.list_artifacts(run_id)]
        except Exception:
            artifacts = []

        info = {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "status": run.info.status,
            "start_time": run.info.start_time,
            "end_time": run.info.end_time,
            "artifact_uri": run.info.artifact_uri,
            "lifecycle_stage": run.info.lifecycle_stage,
        }

        try:
            exp = client.get_experiment(run.info.experiment_id)
            info["experiment_name"] = exp.name
        except Exception:
            info["experiment_name"] = "Unknown"

        return {
            "info": info,
            "params": params,
            "metrics": metrics,
            "metric_history": metric_history,
            "tags": tags,
            "artifacts": artifacts,
        }
    except Exception as e:
        return {"error": str(e)}

def get_model_signature(model_name, version=None):
    """Fetch model signature (input/output schema) from MLflow registry."""
    try:
        from mlflow.tracking import MlflowClient
        import mlflow
        client = MlflowClient()
        if version is None:
            versions = client.search_model_versions(f"name='{model_name}'")
            if not versions: return None
            model_version = sorted(versions, key=lambda item: int(item.version), reverse=True)[0]
        else:
            model_version = client.get_model_version(model_name, version)
            
        model_uri = f"models:/{model_name}/{model_version.version}"
        mlflow_model = mlflow.models.Model.load(model_uri)
        return mlflow_model.signature
    except Exception as e:
        print(f"Error fetching model signature: {e}")
        return None
