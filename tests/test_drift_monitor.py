import json

import numpy as np
import pandas as pd

from src.core import drift_monitor


def _frames(shift: float, rows: int = 200):
    rng = np.random.default_rng(0)
    baseline = pd.DataFrame({"age": rng.normal(40, 5, 500), "city": rng.choice(["a", "b"], 500)})
    live = pd.DataFrame(
        {
            "age": rng.normal(40 + shift, 5, rows),
            "city": rng.choice(["a", "b"], rows),
            "__timestamp": "2026-01-01T00:00:00+00:00",
            "__prediction": 1,
        }
    )
    return baseline, live


def test_shifted_feature_is_reported_and_metadata_ignored():
    baseline, live = _frames(shift=15)
    summary = drift_monitor.check_drift(baseline, live)
    assert summary["drifted_features"] == ["age"]
    assert summary["features_checked"] == 2


def test_stable_feed_reports_no_drift():
    baseline, live = _frames(shift=0)
    assert drift_monitor.check_drift(baseline, live)["drifted_features"] == []


def test_too_little_telemetry_is_not_a_verdict():
    baseline, live = _frames(shift=15, rows=5)
    assert drift_monitor.check_drift(baseline, live) is None


def test_alert_is_appended_as_json_line(tmp_path, monkeypatch):
    posted = []
    monkeypatch.setattr("requests.post", lambda url, json, timeout: posted.append((url, json)) or _Ok())
    summary = {"drifted_features": ["age"], "checked_at": "now"}
    log = tmp_path / "alerts.jsonl"
    drift_monitor.record_alert(summary, log_path=log, webhook="https://example.test/hook")
    assert json.loads(log.read_text().splitlines()[0])["drifted_features"] == ["age"]
    assert posted == [("https://example.test/hook", summary)]


class _Ok:
    def raise_for_status(self):
        return None
