import json
from pathlib import Path

import pytest

from watcher.parsers import (
    extract_run_data,
    parse_api_messages,
    parse_task_metadata,
    parse_ui_messages,
)


@pytest.fixture
def task_dir(tmp_path: Path) -> Path:
    """Create a fake task directory with all three JSON files."""
    task_dir = tmp_path / "tasks" / "abc-123"
    task_dir.mkdir(parents=True)

    metadata = {
        "id": "abc-123",
        "task": "Fix the login bug",
        "tokensIn": 5000,
        "tokensOut": 1200,
        "cacheWrites": 100,
        "cacheReads": 200,
        "totalCost": 0.05,
        "workspace": "/home/user/project",
        "mode": "code",
        "apiConfigName": "anthropic-default",
        "status": "completed",
        "ts": 1700000000000,
        "number": 1,
    }
    (task_dir / "task_metadata.json").write_text(json.dumps(metadata))

    api_msgs = [
        {"role": "user", "content": "Fix the login bug"},
        {"role": "assistant", "content": [{"type": "text", "text": "I'll fix it"}]},
    ]
    (task_dir / "api_conversation_history.json").write_text(json.dumps(api_msgs))

    ui_msgs = [
        {"ts": 1700000000000, "type": "say", "say": "api_req_started", "text": "{}"},
        {"ts": 1700000001000, "type": "say", "say": "completion_result", "text": "Done"},
    ]
    (task_dir / "ui_messages.json").write_text(json.dumps(ui_msgs))

    return task_dir


def test_parse_task_metadata(task_dir: Path):
    result = parse_task_metadata(task_dir / "task_metadata.json")
    assert result is not None
    assert result["id"] == "abc-123"
    assert result["tokensIn"] == 5000


def test_parse_task_metadata_missing_file(tmp_path: Path):
    result = parse_task_metadata(tmp_path / "nonexistent.json")
    assert result is None


def test_parse_task_metadata_invalid_json(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text("not json{{{")
    result = parse_task_metadata(bad)
    assert result is None


def test_parse_api_messages(task_dir: Path):
    result = parse_api_messages(task_dir / "api_conversation_history.json")
    assert result is not None
    assert len(result) == 2
    assert result[0]["role"] == "user"


def test_parse_ui_messages(task_dir: Path):
    result = parse_ui_messages(task_dir / "ui_messages.json")
    assert result is not None
    assert len(result) == 2
    assert result[0]["say"] == "api_req_started"


def test_extract_run_data(task_dir: Path):
    data = extract_run_data(task_dir)
    assert data is not None
    assert data["task_id"] == "abc-123"
    assert data["params"]["mode"] == "code"
    assert data["params"]["workspace"] == "/home/user/project"
    assert data["metrics"]["tokens_in"] == 5000
    assert data["metrics"]["tokens_out"] == 1200
    assert data["metrics"]["total_cost"] == 0.05
    assert "api_conversation_history.json" in data["artifacts"]
    assert "ui_messages.json" in data["artifacts"]


def test_extract_run_data_missing_metadata(tmp_path: Path):
    """If task_metadata.json is missing, return None."""
    empty_dir = tmp_path / "tasks" / "empty"
    empty_dir.mkdir(parents=True)
    result = extract_run_data(empty_dir)
    assert result is None


def _write_metadata_only(task_dir: Path, metadata: dict) -> None:
    task_dir.mkdir(parents=True)
    (task_dir / "task_metadata.json").write_text(json.dumps(metadata))


def test_extract_run_data_non_numeric_tokens_returns_none(tmp_path: Path):
    """A string-that-doesn't-parse tokensIn must yield None, not raise."""
    task_dir = tmp_path / "tasks" / "bad-tokens"
    _write_metadata_only(
        task_dir,
        {"id": "bad-tokens", "task": "x", "tokensIn": "abc"},
    )
    assert extract_run_data(task_dir) is None


def test_extract_run_data_nested_object_tokens_returns_none(tmp_path: Path):
    """A nested-object tokensIn (float() raises TypeError) must yield None."""
    task_dir = tmp_path / "tasks" / "nested-tokens"
    _write_metadata_only(
        task_dir,
        {"id": "nested-tokens", "task": "x", "tokensIn": {"weird": 1}},
    )
    assert extract_run_data(task_dir) is None


def test_parse_api_req_usage_extracts_per_turn_numbers():
    from watcher.parsers import parse_api_req_usage
    msgs = [
        {"ts": 1000, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 100, "tokensOut": 50, "cost": 0.005, "apiProtocol": "anthropic"}'},
        {"ts": 2000, "type": "say", "say": "completion_result", "text": "done"},
        {"ts": 3000, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 200, "tokensOut": 80, "cost": 0.01}'},
    ]
    usage = parse_api_req_usage(msgs)
    assert len(usage) == 2
    assert usage[0] == {"tokens_in": 100.0, "tokens_out": 50.0, "cost": 0.005, "ts": 1000}
    assert usage[1] == {"tokens_in": 200.0, "tokens_out": 80.0, "cost": 0.01, "ts": 3000}


def test_parse_api_req_usage_skips_bad_json():
    from watcher.parsers import parse_api_req_usage
    msgs = [
        {"ts": 1000, "type": "say", "say": "api_req_started", "text": "not json"},
        {"ts": 2000, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 10, "tokensOut": 5, "cost": 0.001}'},
    ]
    usage = parse_api_req_usage(msgs)
    assert len(usage) == 1
    assert usage[0]["tokens_in"] == 10.0


def test_parse_api_req_usage_empty():
    from watcher.parsers import parse_api_req_usage
    assert parse_api_req_usage([]) == []


def test_parse_condense_events():
    from watcher.parsers import parse_condense_events
    msgs = [
        {"ts": 1000, "type": "say", "say": "condense_context",
         "contextCondense": {"newContextTokens": 5000, "cost": 0.05}},
        {"ts": 2000, "type": "say", "say": "api_req_started", "text": "{}"},
    ]
    events = parse_condense_events(msgs)
    assert events == [{"cost": 0.05, "new_context_tokens": 5000, "ts": 1000}]


def test_parse_condense_events_missing_field_defaults():
    from watcher.parsers import parse_condense_events
    msgs = [{"ts": 1000, "type": "say", "say": "condense_context"}]
    events = parse_condense_events(msgs)
    assert events == [{"cost": 0.0, "new_context_tokens": 0, "ts": 1000}]


def test_parse_api_req_usage_skips_non_numeric_tokens():
    """A non-numeric tokensIn must skip only that message, not abort the list."""
    from watcher.parsers import parse_api_req_usage
    msgs = [
        {"ts": 1000, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": "abc", "tokensOut": 5, "cost": 0.001}'},
        {"ts": 2000, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 10, "tokensOut": 5, "cost": 0.001}'},
    ]
    usage = parse_api_req_usage(msgs)
    assert len(usage) == 1
    assert usage[0] == {"tokens_in": 10.0, "tokens_out": 5.0, "cost": 0.001, "ts": 2000}


def test_parse_condense_events_non_dict_context_condense():
    """A string contextCondense must be skipped, not raise AttributeError."""
    from watcher.parsers import parse_condense_events
    msgs = [
        {"ts": 1000, "type": "say", "say": "condense_context",
         "contextCondense": "not a dict"},
        {"ts": 2000, "type": "say", "say": "condense_context",
         "contextCondense": {"newContextTokens": 100, "cost": 0.01}},
    ]
    events = parse_condense_events(msgs)
    assert events == [{"cost": 0.01, "new_context_tokens": 100, "ts": 2000}]
