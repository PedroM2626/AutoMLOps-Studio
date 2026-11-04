import importlib
import os
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.tracking.telemetry import TelemetryStore

HEADERS = {"x-api-key": "test-key"}


class DummyProcessor:
    def transform(self, df):
        return df.values, None


class DummyModel:
    def predict(self, X):
        return np.array([1] * len(X))


@pytest.fixture
def api_module(monkeypatch, tmp_path):
    monkeypatch.setenv("API_SECRET_KEY", "test-key")
    monkeypatch.setenv("API_MAX_ROWS", "3")
    monkeypatch.setenv("API_MAX_BODY_BYTES", "2000")
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "5")
    import api

    module = importlib.reload(api)
    module.model_assets.update(processor=DummyProcessor(), model=DummyModel(), model_name="dummy.pkl")
    module.telemetry_store = TelemetryStore(str(tmp_path / "telemetry.db"))
    return module


def test_row_cap_and_empty_payload(api_module):
    client = TestClient(api_module.app)
    too_many = {"data": [{"x": i} for i in range(4)]}
    assert client.post("/predict", headers=HEADERS, json=too_many).status_code == 413
    assert client.post("/predict", headers=HEADERS, json={"data": []}).status_code == 400


def test_oversized_body_is_rejected_before_parsing(api_module):
    client = TestClient(api_module.app)
    big = {"data": [{"x": "y" * 3000}]}
    assert client.post("/predict", headers=HEADERS, json=big).status_code == 413


def test_rate_limit_returns_429_with_retry_after(api_module):
    client = TestClient(api_module.app)
    statuses = [client.post("/predict", headers=HEADERS, json={"data": [{"x": 1}]}).status_code for _ in range(6)]
    assert statuses[:5] == [200] * 5
    assert statuses[5] == 429
    limited = client.post("/predict", headers=HEADERS, json={"data": [{"x": 1}]})
    assert int(limited.headers["Retry-After"]) >= 1


def test_metrics_require_key_and_count_traffic(api_module):
    client = TestClient(api_module.app)
    assert client.get("/metrics").status_code == 422
    assert client.get("/metrics", headers={"x-api-key": "wrong"}).status_code == 403

    client.post("/predict", headers=HEADERS, json={"data": [{"x": 1}, {"x": 2}]})
    body = client.get("/metrics", headers=HEADERS).text
    assert "automlops_api_predicted_rows_total 2.0" in body
    assert "automlops_api_model_loaded 1.0" in body
    assert 'route="/predict",status="200"' in body


def test_models_listing_and_reload_rejects_path_traversal(api_module):
    client = TestClient(api_module.app)
    assert client.get("/models", headers=HEADERS).json()["active"] == "dummy.pkl"
    assert client.post("/models/reload", headers=HEADERS, params={"model": "../secret.pkl"}).status_code == 400
    assert client.post("/models/reload", headers=HEADERS, params={"model": "missing.pkl"}).status_code == 404


def test_unexpected_failure_does_not_leak_exception_text(api_module):
    class Exploding:
        def predict(self, X):
            raise RuntimeError("secret path C:/private/model.pkl")

    api_module.model_assets["model"] = Exploding()
    response = TestClient(api_module.app).post("/predict", headers=HEADERS, json={"data": [{"x": 1}]})
    assert response.status_code == 500
    assert "secret" not in response.text


def test_telemetry_purge_removes_only_old_rows(tmp_path):
    store = TelemetryStore(str(tmp_path / "t.db"))
    store.log_inference([{"x": 1}], [1], "m")
    store.log_inference([{"x": 2}], [1], "m")
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(
            "UPDATE inference_logs SET timestamp_utc = '2000-01-01T00:00:00+00:00' WHERE id = 1"
        )
    assert store.purge_older_than(30) == 1
    assert len(store.to_dataframe()) == 1
    assert os.path.exists(store.db_path)
