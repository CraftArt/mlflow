import json
import time
from pathlib import Path
from unittest.mock import patch

from watcher.config import WatcherConfig
from watcher.watcher import TaskWatcher


def _make_config(tmp_path: Path) -> WatcherConfig:
    return WatcherConfig(
        tracking_uri="http://localhost:5002",
        experiment_name="roocode-traces",
        global_storage_path=tmp_path,
        state_file=tmp_path / "state.json",
        debounce_seconds=0.1,
        initial_scan_hours=0.0,
        trace_enabled=False,
        trace_max_messages=500,
    )


def _write_task_files(task_dir: Path, task_id: str = "test-task"):
    task_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "id": task_id,
        "task": "Test task",
        "tokensIn": 100,
        "tokensOut": 50,
        "totalCost": 0.01,
        "workspace": "/tmp",
        "mode": "code",
        "status": "completed",
        "ts": 1700000000000,
        "number": 1,
    }
    (task_dir / "task_metadata.json").write_text(json.dumps(metadata))
    (task_dir / "api_conversation_history.json").write_text(json.dumps([]))
    (task_dir / "ui_messages.json").write_text(json.dumps([]))


@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_logs_to_mlflow(mock_log, tmp_path: Path):
    config = _make_config(tmp_path)
    watcher = TaskWatcher(config)

    task_dir = tmp_path / "tasks" / "test-task"
    _write_task_files(task_dir)

    watcher.process_task_dir(task_dir)

    mock_log.assert_called_once()
    call_args = mock_log.call_args
    run_data = call_args[0][0]
    assert run_data["task_id"] == "test-task"


@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_skips_if_already_processed(mock_log, tmp_path: Path):
    config = _make_config(tmp_path)
    watcher = TaskWatcher(config)

    task_dir = tmp_path / "tasks" / "test-task"
    _write_task_files(task_dir)

    # First call processes
    watcher.process_task_dir(task_dir)
    assert mock_log.call_count == 1

    # Second call with same mtime should skip
    watcher.process_task_dir(task_dir)
    assert mock_log.call_count == 1  # Still 1, not 2


@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_reprocesses_on_new_mtime(mock_log, tmp_path: Path):
    config = _make_config(tmp_path)
    watcher = TaskWatcher(config)

    task_dir = tmp_path / "tasks" / "test-task"
    _write_task_files(task_dir)

    watcher.process_task_dir(task_dir)
    assert mock_log.call_count == 1

    # Simulate a file update (newer mtime)
    time.sleep(0.01)
    metadata = json.loads((task_dir / "task_metadata.json").read_text())
    metadata["tokensIn"] = 200
    (task_dir / "task_metadata.json").write_text(json.dumps(metadata))

    watcher.process_task_dir(task_dir)
    assert mock_log.call_count == 2


@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_ignores_missing_metadata(mock_log, tmp_path: Path):
    config = _make_config(tmp_path)
    watcher = TaskWatcher(config)

    task_dir = tmp_path / "tasks" / "empty-task"
    task_dir.mkdir(parents=True)
    # No task_metadata.json

    watcher.process_task_dir(task_dir)
    mock_log.assert_not_called()


@patch("watcher.watcher.log_task_to_mlflow")
@patch("watcher.watcher.extract_run_data", side_effect=RuntimeError("boom"))
def test_process_task_dir_does_not_propagate_exceptions(mock_extract, mock_log, tmp_path: Path):
    """Any exception inside process_task_dir must be caught, not raised.

    This method runs on the flush thread; an uncaught exception (e.g. a
    TOCTOU race where the metadata file is deleted between the exists()
    check and stat(), or a corrupt state file) would silently kill the
    thread and stop all logging forever.
    """
    config = _make_config(tmp_path)
    watcher = TaskWatcher(config)

    task_dir = tmp_path / "tasks" / "test-task"
    _write_task_files(task_dir)

    # Must NOT raise, even though extract_run_data blows up.
    watcher.process_task_dir(task_dir)

    mock_log.assert_not_called()


@patch("watcher.watcher.Observer")
@patch("watcher.watcher.log_task_to_mlflow")
def test_stop_joins_flush_thread_and_force_flushes_young_task(
    mock_log, mock_observer_cls, tmp_path: Path
):
    """stop() must join the flush thread and force-flush a pending task that is
    younger than the debounce window (I2 + I3).
    """
    config = _make_config(tmp_path)  # debounce_seconds=0.1
    watcher = TaskWatcher(config)
    watcher.start()

    task_dir = tmp_path / "tasks" / "test-task"
    _write_task_files(task_dir)

    # Simulate a task that completed 0.01s ago — younger than the 0.1s debounce,
    # so a non-forced flush would drop it.
    watcher._handler._pending["test-task"] = time.time() - 0.01

    flush_thread = watcher._flush_thread
    assert flush_thread is not None
    assert flush_thread.is_alive()

    watcher.stop()

    # The flush thread must have been joined (no longer running).
    assert not flush_thread.is_alive()
    # The young pending task must have been force-flushed on stop.
    mock_log.assert_called_once()
