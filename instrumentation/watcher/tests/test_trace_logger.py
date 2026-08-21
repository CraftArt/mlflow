from unittest.mock import MagicMock, patch

from watcher.config import WatcherConfig
from watcher.trace_logger import log_trace_snapshot


def _config(tmp_path):
    return WatcherConfig(
        tracking_uri="http://localhost:5002",
        experiment_name="roocode-traces",
        global_storage_path=tmp_path,
        state_file=tmp_path / "state.json",
        debounce_seconds=0.1,
        initial_scan_hours=0.0,
        trace_enabled=True,
        trace_max_messages=500,
    )


def _tree():
    root = {
        "name": "roocode-task-t1", "span_type": "CHAIN", "parent": None,
        "inputs": {"messages": [{"role": "user", "content": "hi"}]},
        "outputs": {"choices": [{"message": {"role": "assistant", "content": "yo"}}]},
        "attributes": None,
        "metadata": {"mlflow.trace.session": "t1"},
        "start_time_ns": 1_000, "end_time_ns": 3_000,
    }
    llm = {
        "name": "turn-1", "span_type": "LLM", "parent": root,
        "inputs": {"messages": [], "model": "m"},
        "outputs": {"text": "yo"},
        "attributes": {"mlflow.chat.tokenUsage": {"input_tokens": 1, "output_tokens": 2,
                                                  "total_tokens": 3},
                       "mlflow.llm.cost": 0.001, "mlflow.llm.model": "m"},
        "metadata": None,
        "start_time_ns": 1_000, "end_time_ns": 2_000,
    }
    return {"task_id": "t1", "session_id": "t1", "root": root,
            "spans": [root, llm], "warnings": [], "skipped_blocks": 0,
            "api_msg_count": 2, "last_api_ts": 2, "ui_msg_count": 0, "last_ui_ts": 0}


@patch("watcher.trace_logger.mlflow")
def test_log_trace_snapshot_emits_spans_in_order(mock_mlflow, tmp_path):
    mock_span_root = MagicMock()
    mock_span_root.trace_id = "tr-test"
    mock_span_llm = MagicMock()
    mock_mlflow.start_span_no_context.side_effect = [mock_span_root, mock_span_llm]

    trace_id = log_trace_snapshot(_tree(), _config(tmp_path), run_id="run-123")

    assert trace_id == "tr-test"
    calls = mock_mlflow.start_span_no_context.call_args_list
    assert len(calls) == 2
    # root first, with session metadata
    root_call = calls[0]
    assert root_call.kwargs["name"] == "roocode-task-t1"
    assert root_call.kwargs["span_type"] == "CHAIN"
    assert root_call.kwargs["parent_span"] is None
    assert root_call.kwargs["metadata"]["mlflow.trace.session"] == "t1"
    assert root_call.kwargs["start_time_ns"] == 1_000
    # child second, parent = the live root span object
    llm_call = calls[1]
    assert llm_call.kwargs["parent_span"] is mock_span_root
    assert llm_call.kwargs["attributes"]["mlflow.llm.cost"] == 0.001
    # outputs set, spans ended
    mock_span_root.set_outputs.assert_called_once()
    mock_span_root.end.assert_called_once_with(end_time_ns=3_000)
    mock_span_llm.end.assert_called_once_with(end_time_ns=2_000)
    # emitted under the resumed run
    mock_mlflow.start_run.assert_called_once_with(run_id="run-123")


@patch("watcher.trace_logger.mlflow")
def test_log_trace_snapshot_skips_none_outputs(mock_mlflow, tmp_path):
    tree = _tree()
    tree["spans"][1]["outputs"] = None
    mock_span_root = MagicMock()
    mock_span_root.trace_id = "tr-x"
    mock_span_llm = MagicMock()
    mock_mlflow.start_span_no_context.side_effect = [mock_span_root, mock_span_llm]
    log_trace_snapshot(tree, _config(tmp_path), run_id="run-1")
    mock_span_llm.set_outputs.assert_not_called()
