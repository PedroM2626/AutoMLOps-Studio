"""Scheduled drift check: compare serving telemetry against a baseline dataset.

Run it from cron, Windows Task Scheduler or a CI schedule::

    python -m src.core.drift_monitor --dataset my_training_data --since-days 7

Exit codes: 0 no drift, 2 drift detected, 3 not enough telemetry to decide. Every run that
finds drift appends a JSON line to ``data_lake/monitoring/alerts.jsonl`` and, when
``--webhook`` (or ``DRIFT_ALERT_WEBHOOK``) is set, POSTs the same payload to that URL.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.core.data_lake import DataLake
from src.core.drift import DriftDetector
from src.tracking.telemetry import TelemetryStore

EXIT_OK, EXIT_DRIFT, EXIT_NO_DATA = 0, 2, 3
DEFAULT_ALERT_LOG = Path("data_lake/monitoring/alerts.jsonl")


def check_drift(
    baseline: pd.DataFrame,
    telemetry: pd.DataFrame,
    threshold: float = 0.05,
    min_rows: int = 30,
) -> dict[str, Any] | None:
    """Return a summary of the drifted features, or None when there is too little data.

    Telemetry metadata columns (``__timestamp`` etc.) are dropped, and only columns present
    on both sides are compared.
    """
    if telemetry is None or len(telemetry) < min_rows:
        return None
    features = telemetry.drop(columns=[c for c in telemetry.columns if c.startswith("__")])
    shared = [c for c in baseline.columns if c in features.columns]
    if not shared:
        return None
    report = DriftDetector.detect_drift(baseline[shared], features[shared], threshold=threshold)
    drifted = sorted(col for col, result in report.items() if result["drift_detected"])
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "threshold": threshold,
        "rows_compared": int(len(features)),
        "features_checked": len(report),
        "drifted_features": drifted,
        "details": {col: report[col] for col in drifted},
    }


def record_alert(summary: dict[str, Any], log_path: Path = DEFAULT_ALERT_LOG, webhook: str | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, default=str) + "\n")
    if webhook:
        import requests

        requests.post(webhook, json=summary, timeout=10).raise_for_status()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare serving telemetry with a baseline dataset.")
    parser.add_argument("--dataset", required=True, help="Data Lake dataset used as the baseline")
    parser.add_argument("--version", help="Dataset version (default: newest)")
    parser.add_argument("--since-days", type=int, default=7, help="Only use telemetry from the last N days")
    parser.add_argument("--threshold", type=float, default=0.05, help="p-value below which a feature drifted")
    parser.add_argument("--min-rows", type=int, default=30, help="Minimum telemetry rows needed to decide")
    parser.add_argument("--webhook", default=os.getenv("DRIFT_ALERT_WEBHOOK"), help="URL to POST alerts to")
    args = parser.parse_args(argv)

    lake = DataLake()
    versions = lake.list_versions(args.dataset)
    if not versions:
        print(f"Dataset '{args.dataset}' has no versions in the Data Lake.", file=sys.stderr)
        return EXIT_NO_DATA
    baseline = lake.load_version(args.dataset, args.version or versions[0])

    summary = check_drift(
        baseline,
        TelemetryStore().to_dataframe(since_days=args.since_days),
        threshold=args.threshold,
        min_rows=args.min_rows,
    )
    if summary is None:
        print("Not enough comparable telemetry to decide.", file=sys.stderr)
        return EXIT_NO_DATA

    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    if summary["drifted_features"]:
        record_alert(summary, webhook=args.webhook)
        return EXIT_DRIFT
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
