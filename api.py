import logging
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from automl_engine import load_pipeline
from src.tracking.telemetry import TelemetryStore

load_dotenv()

logger = logging.getLogger("automlops.api")

MODEL_DIR = "models"


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


API_SECRET_KEY = os.getenv("API_SECRET_KEY")
MAX_ROWS = _int_env("API_MAX_ROWS", 1000)
MAX_BODY_BYTES = _int_env("API_MAX_BODY_BYTES", 5_000_000)
RATE_LIMIT_PER_MINUTE = _int_env("API_RATE_LIMIT_PER_MINUTE", 120)
TELEMETRY_RETENTION_DAYS = _int_env("TELEMETRY_RETENTION_DAYS", 90)

telemetry_store = TelemetryStore()

# A private registry (rather than the global one) so reloading this module, as the tests
# do, does not trip prometheus_client's duplicate-metric guard.
metrics_registry = CollectorRegistry()
REQUESTS = Counter(
    "automlops_api_requests_total", "HTTP requests by route and status",
    ["route", "status"], registry=metrics_registry,
)
LATENCY = Histogram(
    "automlops_api_request_seconds", "HTTP request latency by route",
    ["route"], registry=metrics_registry,
)
PREDICTED_ROWS = Counter(
    "automlops_api_predicted_rows_total", "Rows scored by /predict", registry=metrics_registry,
)
MODEL_LOADED = Gauge(
    "automlops_api_model_loaded", "1 when a model is loaded", registry=metrics_registry,
)


class RateLimiter:
    """Sliding-window limiter keyed by caller, kept in memory (one instance per process)."""

    def __init__(self, limit: int, window_seconds: float = 60.0):
        self.limit = limit
        self.window = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> float:
        """Return 0 when the call is allowed, else the seconds until it would be."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return self.window - (now - hits[0])
            hits.append(now)
            return 0.0


rate_limiter = RateLimiter(RATE_LIMIT_PER_MINUTE)

# Global storage for the loaded pipeline
model_assets = {"processor": None, "model": None, "model_name": None, "loaded_at": None}


def verify_api_key(x_api_key: str = Header(...)):
    if not API_SECRET_KEY:
        raise HTTPException(status_code=503, detail="API is not ready: missing API_SECRET_KEY")
    if not secrets.compare_digest(x_api_key.encode(), API_SECRET_KEY.encode()):
        raise HTTPException(status_code=403, detail="Invalid API Key")
    return x_api_key


def list_model_files() -> list[str]:
    if not os.path.isdir(MODEL_DIR):
        return []
    files = [f for f in os.listdir(MODEL_DIR) if f.endswith(".pkl")]
    return sorted(files, key=lambda f: os.path.getmtime(os.path.join(MODEL_DIR, f)), reverse=True)


def load_model_file(filename: str) -> bool:
    """Load one pipeline from ``models/``. Only plain file names are accepted."""
    if filename != os.path.basename(filename) or not filename.endswith(".pkl"):
        raise ValueError("model must be a .pkl file name inside models/")
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.isfile(path):
        return False
    processor, model = load_pipeline(path)
    model_assets.update(processor=processor, model=model, model_name=filename, loaded_at=time.time())
    MODEL_LOADED.set(1)
    return True


def load_latest_model() -> bool:
    files = list_model_files()
    return bool(files) and load_model_file(files[0])


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not API_SECRET_KEY:
        raise RuntimeError("Missing required environment variable API_SECRET_KEY")
    try:
        telemetry_store.purge_older_than(TELEMETRY_RETENTION_DAYS)
    except Exception:
        logger.exception("Telemetry retention purge failed")
    load_latest_model()
    yield


app = FastAPI(title="AutoML Model Serving API", lifespan=lifespan)


@app.middleware("http")
async def guard_and_measure(request: Request, call_next):
    route = request.url.path
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        response = JSONResponse(
            status_code=413, content={"detail": f"Request body exceeds {MAX_BODY_BYTES} bytes"}
        )
    else:
        started = time.perf_counter()
        response = await call_next(request)
        LATENCY.labels(route).observe(time.perf_counter() - started)
    REQUESTS.labels(route, str(response.status_code)).inc()
    return response


def enforce_rate_limit(request: Request):
    # Keyed on the caller's address: the key is shared, so keying on it alone would let one
    # noisy client starve the rest.
    caller = request.client.host if request.client else "unknown"
    retry_after = rate_limiter.check(caller)
    if retry_after:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )


@app.get("/")
def read_root():
    return {"status": "online", "model_loaded": model_assets["model"] is not None}


@app.get("/health/live")
def health_live():
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready():
    ready = bool(API_SECRET_KEY) and model_assets["model"] is not None
    if not ready:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "has_api_key": bool(API_SECRET_KEY),
                "model_loaded": model_assets["model"] is not None,
            },
        )
    return {"status": "ready", "model": model_assets.get("model_name")}


@app.get("/metrics", dependencies=[Depends(verify_api_key)])
def metrics():
    MODEL_LOADED.set(1 if model_assets["model"] is not None else 0)
    return Response(generate_latest(metrics_registry), media_type=CONTENT_TYPE_LATEST)


@app.get("/models", dependencies=[Depends(verify_api_key)])
def list_models():
    return {"active": model_assets.get("model_name"), "available": list_model_files()}


@app.post("/models/reload", dependencies=[Depends(verify_api_key)])
def reload_model(model: str | None = None):
    """Load ``model`` (a .pkl name from /models), or the newest one when omitted."""
    try:
        loaded = load_model_file(model) if model else load_latest_model()
    except ValueError as invalid:
        raise HTTPException(status_code=400, detail=str(invalid))
    if not loaded:
        raise HTTPException(status_code=404, detail="No matching model found in models/")
    return {"active": model_assets["model_name"]}


class PredictionRequest(BaseModel):
    data: list[dict[str, Any]]


@app.post("/predict", dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)])
def predict(request: PredictionRequest):
    if not request.data:
        raise HTTPException(status_code=400, detail="Empty payload: no rows to score.")
    if len(request.data) > MAX_ROWS:
        raise HTTPException(status_code=413, detail=f"At most {MAX_ROWS} rows per request")

    if model_assets["model"] is None:
        if not load_latest_model():
            raise HTTPException(status_code=503, detail="No model loaded. Train a model first.")

    try:
        df = pd.DataFrame(request.data)
        # AutoMLDataProcessor.transform returns the (X, y) pair, like fit_transform;
        # feeding that tuple to predict failed every real serving request.
        X_proc, _ = model_assets["processor"].transform(df)
        predictions = model_assets["model"].predict(X_proc)

        # If classifier and label encoder exists, inverse transform
        if (hasattr(model_assets["processor"], "label_encoder") and model_assets["processor"].label_encoder
                and hasattr(model_assets["processor"], "task_type") and model_assets["processor"].task_type in ("classification", "forecast_classification")):
            try:
                pred_classes = model_assets["processor"].label_encoder.inverse_transform(predictions)
                result = pred_classes.tolist()
            except (ValueError, IndexError):
                result = predictions.tolist()
        else:
            result = predictions.tolist()

        # Telemetry logging in SQLite for safe concurrent writes.
        try:
            telemetry_store.log_inference(
                payload_rows=request.data,
                predictions=result,
                model_version=model_assets.get("model_name") or "unknown",
            )
        except Exception:
            logger.exception("Failed to log telemetry")

        PREDICTED_ROWS.inc(len(result))
        return {"predictions": result}
    except (ValueError, KeyError, TypeError) as invalid_input:
        # Missing or malformed columns are the caller's problem, not a server fault.
        raise HTTPException(status_code=400, detail=str(invalid_input))
    except Exception:
        # The exception text can carry file paths or data, so it stays in the server log.
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed; see the server log.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
