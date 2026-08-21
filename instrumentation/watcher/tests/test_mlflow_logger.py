from pathlib import Path
from unittest.mock import MagicMock, patch

from watcher.config import WatcherConfig
from watcher.mlflow_logger import log_task_to_mlflow


def _make_config(tmp_path: Path) -> WatcherConfig:
    return WatcherConfig(
        tracking_uri="http://localhost:5002",
        experiment_name="roocode-traces",
        global_storage_path=tmp_path,
        state_file=tmp_path / "state.json",
        debounce_seconds=1.0,
        initial_scan_hours=0.0,
        trace_enabled=False,
        trace_max_messages=500,
    )


def _make_run_data(tmp_path: Path) -> dict:
    task_dir = tmp_path / "tasks" / "test-task"
    task_dir.mkdir(parents=True)
    (task_dir / "task_metadata.json").write_text("{}")
    (task_dir / "api_conversation_history.json").write_text("[]")
    (task_dir / "ui_messages.json").write_text("[]")
    return {
        "task_id": "test-task",
        "params": {"mode": "code", "workspace": "/tmp", "task_id": "test-task"},
        "metrics": {"tokens_in": 100.0, "tokens_out": 50.0, "total_cost": 0.01},
        "artifacts": ["task_metadata.json", "api_conversation_history.json"],
        "task_dir": task_dir,
    }


@patch("watcher.mlflow_logger.mlflow")
def test_log_task_creates_run(mock_mlflow, tmp_path: Path):
    mock_mlflow.set_tracking_uri = MagicMock()
    mock_mlflow.start_run = MagicMock()
    mock_run = MagicMock()
    mock_run.info.run_id = "run-123"
    mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=mock_run)
    mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)
    mock_mlflow.log_param = MagicMock()
    mock_mlflow.log_metric = MagicMock()
    mock_mlflow.log_artifact = MagicMock()

    config = _make_config(tmp_path)
    run_data = _make_run_data(tmp_path)

    run_id = log_task_to_mlflow(run_data, config)

    assert run_id == "run-123"
    mock_mlflow.set_tracking_uri.assert_called_once_with("http://localhost:5002")
    mock_mlflow.set_experiment.assert_called_once_with("roocode-traces")
    mock_mlflow.log_param.assert_called()
    mock_mlflow.log_metric.assert_called()
    mock_mlflow.log_artifact.assert_called()


@patch("watcher.mlflow_logger.mlflow")
def test_log_task_logs_all_params(mock_mlflow, tmp_path: Path):
    mock_mlflow.set_tracking_uri = MagicMock()
    mock_run = MagicMock()
    mock_run.info.run_id = "run-456"
    mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=mock_run)
    mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)
    mock_mlflow.log_param = MagicMock()
    mock_mlflow.log_metric = MagicMock()
    mock_mlflow.log_artifact = MagicMock()

    config = _make_config(tmp_path)
    run_data = _make_run_data(tmp_path)
    log_task_to_mlflow(run_data, config)

    # Verify all params were logged
    logged_params = {call.args[0] for call in mock_mlflow.log_param.call_args_list}
    assert "mode" in logged_params
    assert "workspace" in logged_params
    assert "task_id" in logged_params


@patch("watcher.mlflow_logger.mlflow")
def test_log_task_logs_all_metrics(mock_mlflow, tmp_path: Path):
    mock_mlflow.set_tracking_uri = MagicMock()
    mock_run = MagicMock()
    mock_run.info.run_id = "run-789"
    mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=mock_run)
    mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)
    mock_mlflow.log_param = MagicMock()
    mock_mlflow.log_metric = MagicMock()
    mock_mlflow.log_artifact = MagicMock()

    config = _make_config(tmp_path)
    run_data = _make_run_data(tmp_path)
    log_task_to_mlflow(run_data, config)

    logged_metrics = {call.args[0] for call in mock_mlflow.log_metric.call_args_list}
    assert "tokens_in" in logged_metrics
    assert "tokens_out" in logged_metrics
    assert "total_cost" in logged_metrics
