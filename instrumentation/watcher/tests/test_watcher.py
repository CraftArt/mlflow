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


def _write_task_with_conversation(task_dir: Path, task_id: str = "conv-task",
                                  n_assistant: int = 2):
    task_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "id": task_id, "task": "conv", "tokensIn": 100, "tokensOut": 50,
        "totalCost": 0.01, "workspace": "/tmp", "mode": "code",
        "status": "completed", "ts": 1700000000000, "number": 1,
    }
    (task_dir / "task_metadata.json").write_text(json.dumps(metadata))
    api = [{"role": "user", "content": "hi", "ts": 1000}]
    for i in range(n_assistant):
        api.append({"role": "assistant", "ts": 2000 + i,
                    "content": [{"type": "text", "text": f"reply {i}"}]})
    (task_dir / "api_conversation_history.json").write_text(json.dumps(api))
    ui = [{"ts": 1000, "type": "say", "say": "api_req_started",
           "text": '{"tokensIn": 10, "tokensOut": 5, "cost": 0.001}'}]
    (task_dir / "ui_messages.json").write_text(json.dumps(ui))


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_emits_trace_snapshot(mock_log, mock_trace, tmp_path):
    mock_log.return_value = "run-123"
    mock_trace.return_value = "trace-abc"
    config = _make_config(tmp_path)
    config.trace_enabled = True
    watcher = TaskWatcher(config)
    task_dir = tmp_path / "tasks" / "conv-task"
    _write_task_with_conversation(task_dir)

    watcher.process_task_dir(task_dir)

    mock_log.assert_called_once()
    mock_trace.assert_called_once()
    tree_arg = mock_trace.call_args[0][0]
    assert tree_arg["task_id"] == "conv-task"
    assert tree_arg["api_msg_count"] == 3
    # state now has a snapshot key
    assert watcher._state.snapshot_key("conv-task") is not None


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_no_new_trace_without_growth(mock_log, mock_trace, tmp_path):
    mock_log.return_value = "run-123"
    mock_trace.return_value = "trace-abc"
    config = _make_config(tmp_path)
    config.trace_enabled = True
    watcher = TaskWatcher(config)
    task_dir = tmp_path / "tasks" / "conv-task"
    _write_task_with_conversation(task_dir)

    watcher.process_task_dir(task_dir)
    assert mock_trace.call_count == 1

    # metadata mtime changes (new summary run) but conversation unchanged:
    time.sleep(0.01)
    meta = json.loads((task_dir / "task_metadata.json").read_text())
    meta["status"] = "abandoned"
    (task_dir / "task_metadata.json").write_text(json.dumps(meta))

    watcher.process_task_dir(task_dir)
    assert mock_log.call_count == 2      # new summary run
    assert mock_trace.call_count == 1    # but NO new trace snapshot


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_new_trace_on_conversation_growth(mock_log, mock_trace, tmp_path):
    mock_log.return_value = "run-123"
    mock_trace.return_value = "trace-abc"
    config = _make_config(tmp_path)
    config.trace_enabled = True
    watcher = TaskWatcher(config)
    task_dir = tmp_path / "tasks" / "conv-task"
    _write_task_with_conversation(task_dir, n_assistant=2)

    watcher.process_task_dir(task_dir)
    assert mock_trace.call_count == 1

    # append a new assistant turn
    api = json.loads((task_dir / "api_conversation_history.json").read_text())
    api.append({"role": "assistant", "ts": 9999,
                "content": [{"type": "text", "text": "more"}]})
    (task_dir / "api_conversation_history.json").write_text(json.dumps(api))
    time.sleep(0.01)
    meta = json.loads((task_dir / "task_metadata.json").read_text())
    meta["tokensIn"] = 150
    (task_dir / "task_metadata.json").write_text(json.dumps(meta))

    watcher.process_task_dir(task_dir)
    assert mock_trace.call_count == 2


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_trace_disabled(mock_log, mock_trace, tmp_path):
    mock_log.return_value = "run-123"
    config = _make_config(tmp_path)
    config.trace_enabled = False
    watcher = TaskWatcher(config)
    task_dir = tmp_path / "tasks" / "conv-task"
    _write_task_with_conversation(task_dir)

    watcher.process_task_dir(task_dir)
    mock_log.assert_called_once()
    mock_trace.assert_not_called()


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_trace_max_messages_cap(mock_log, mock_trace, tmp_path):
    mock_log.return_value = "run-123"
    config = _make_config(tmp_path)
    config.trace_enabled = True
    config.trace_max_messages = 2
    watcher = TaskWatcher(config)
    task_dir = tmp_path / "tasks" / "conv-task"
    _write_task_with_conversation(task_dir, n_assistant=2)  # 3 api msgs > cap 2

    watcher.process_task_dir(task_dir)
    mock_log.assert_called_once()
    mock_trace.assert_not_called()


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_legacy_state_no_run_id_creates_fallback_run(
    mock_log, mock_trace, tmp_path
):
    """Legacy state (mtime-only entry, no run_id): the summary path is
    skipped (is_processed is True) but the trace gate has no run to attach
    to, so it must create a fresh summary run via log_task_to_mlflow and
    emit the trace under that run.
    """
    mock_log.return_value = "run-fallback"
    mock_trace.return_value = "trace-xyz"
    config = _make_config(tmp_path)
    config.trace_enabled = True
    task_dir = tmp_path / "tasks" / "conv-task"
    _write_task_with_conversation(task_dir)

    # Pre-seed a legacy state file: scalar mtime matching the metadata file,
    # so is_processed() is True but get_run_id() returns None.
    mtime = (task_dir / "task_metadata.json").stat().st_mtime
    (tmp_path / "state.json").write_text(json.dumps({"conv-task": mtime}))
    watcher = TaskWatcher(config)

    watcher.process_task_dir(task_dir)

    # Exactly one run: the fallback created by the trace gate (not the
    # summary path, which was skipped as already-processed).
    assert mock_log.call_count == 1
    mock_trace.assert_called_once()
    assert mock_trace.call_args[1]["run_id"] == "run-fallback"
    assert watcher._state.get_run_id("conv-task") == "run-fallback"
    assert watcher._state.snapshot_key("conv-task") is not None


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_process_task_dir_trace_failure_does_not_block_summary(mock_log, mock_trace, tmp_path):
    mock_log.return_value = "run-123"
    config = _make_config(tmp_path)
    config.trace_enabled = True
    mock_trace.side_effect = RuntimeError("mlflow down")
    watcher = TaskWatcher(config)
    task_dir = tmp_path / "tasks" / "conv-task"
    _write_task_with_conversation(task_dir)

    watcher.process_task_dir(task_dir)  # must not raise

    mock_log.assert_called_once()
    # snapshot key NOT recorded -> next flush retries
    assert watcher._state.snapshot_key("conv-task") is None


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_initial_scan_processes_recent_tasks(mock_log, mock_trace, tmp_path):
    mock_log.return_value = "run-123"
    mock_trace.return_value = "trace-abc"
    config = _make_config(tmp_path)
    config.trace_enabled = True
    config.initial_scan_hours = 24.0
    watcher = TaskWatcher(config)
    task_dir = tmp_path / "tasks" / "recent-task"
    _write_task_with_conversation(task_dir, task_id="recent-task")

    watcher.initial_scan()

    mock_log.assert_called_once()
    assert mock_log.call_args[0][0]["task_id"] == "recent-task"


@patch("watcher.watcher.log_trace_snapshot")
@patch("watcher.watcher.log_task_to_mlflow")
def test_initial_scan_disabled_when_zero(mock_log, mock_trace, tmp_path):
    config = _make_config(tmp_path)
    config.initial_scan_hours = 0.0
    watcher = TaskWatcher(config)
    task_dir = tmp_path / "tasks" / "recent-task"
    _write_task_with_conversation(task_dir, task_id="recent-task")

    watcher.initial_scan()

    mock_log.assert_not_called()
