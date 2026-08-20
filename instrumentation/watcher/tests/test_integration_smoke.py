"""
Integration smoke test — requires a running MLflow server.

Run manually:
    MLFLOW_TRACKING_URI=http://localhost:5002 \
    ROO_GLOBAL_STORAGE=/tmp/test-roo-storage \
    python -m pytest tests/test_integration_smoke.py -v -s
"""

import json
import os
import time
from pathlib import Path

import pytest
import requests
import mlflow

from watcher.config import WatcherConfig
from watcher.watcher import TaskWatcher


@pytest.fixture
def roo_storage(tmp_path: Path) -> Path:
    """Create a fake Roo-Code storage directory with one task."""
    tasks_dir = tmp_path / "tasks" / "smoke-test-task"
    tasks_dir.mkdir(parents=True)

    metadata = {
        "id": "smoke-test-task",
        "task": "Smoke test task",
        "tokensIn": 1000,
        "tokensOut": 500,
        "cacheWrites": 50,
        "cacheReads": 100,
        "totalCost": 0.02,
        "workspace": "/tmp/smoke",
        "mode": "code",
        "apiConfigName": "test-profile",
        "status": "completed",
        "ts": int(time.time() * 1000),
        "number": 1,
    }
    (tasks_dir / "task_metadata.json").write_text(json.dumps(metadata))
    (tasks_dir / "api_conversation_history.json").write_text(
        json.dumps([{"role": "user", "content": "hello"}])
    )
    (tasks_dir / "ui_messages.json").write_text(
        json.dumps([{"ts": 1, "type": "say", "say": "completion_result", "text": "hi"}])
    )
    return tmp_path


def test_smoke_end_to_end(roo_storage: Path):
    """
    End-to-end: process a task dir and verify the run appears in MLflow.
    Requires a live MLflow server at MLFLOW_TRACKING_URI.
    """
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5002")

    # Verify MLflow is reachable: distinguish transport-level failure (skip)
    # from an HTTP error response (fail). A server that is up but rejecting
    # requests (e.g. 403 "Invalid Host header") must not be treated as "down".
    try:
        r = requests.get(
            f"{tracking_uri}/api/2.0/mlflow/experiments/search?max_results=1",
            timeout=5,
        )
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        # Timeout covers ConnectTimeout and ReadTimeout (a server that accepts
        # the connection but stalls must skip, not fail).
        pytest.skip(f"MLflow server not reachable at {tracking_uri}")
    if r.status_code >= 400:
        pytest.fail(
            f"MLflow reachable at {tracking_uri} but returned {r.status_code}: "
            f"{r.text[:200]}"
        )

    config = WatcherConfig(
        tracking_uri=tracking_uri,
        experiment_name="roocode-smoke-test",
        global_storage_path=roo_storage,
        state_file=roo_storage / "state.json",
        debounce_seconds=0.1,
        initial_scan_hours=0.1,
        trace_enabled=True,
        trace_max_messages=500,
    )

    watcher = TaskWatcher(config)
    task_dir = roo_storage / "tasks" / "smoke-test-task"
    watcher.process_task_dir(task_dir)

    # Verify the run was created
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=["roocode-smoke-test"])
    assert len(runs) >= 1, "No runs found in MLflow after processing"

    run = runs.iloc[0]
    assert run.get("params.mode") == "code"
    assert run.get("metrics.tokens_in") == 1000.0
    assert run.get("metrics.total_cost") == 0.02

    # Verify idempotency: processing again should not create a new run
    watcher.process_task_dir(task_dir)
    runs_after = mlflow.search_runs(experiment_names=["roocode-smoke-test"])
    assert len(runs_after) == len(runs), "Duplicate run created on reprocess"
