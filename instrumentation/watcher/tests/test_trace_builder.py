import json
from pathlib import Path

from watcher.trace_builder import build_span_tree


def _write_task(task_dir: Path, api_msgs, ui_msgs, metadata=None):
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "api_conversation_history.json").write_text(json.dumps(api_msgs))
    (task_dir / "ui_messages.json").write_text(json.dumps(ui_msgs))
    meta = metadata or {"id": "t1", "task": "do a thing", "mode": "code",
                        "workspace": "/w", "apiConfigName": "profile-x",
                        "status": "completed"}
    (task_dir / "task_metadata.json").write_text(json.dumps(meta))
    return task_dir


def test_build_span_tree_full_conversation(tmp_path):
    api = [
        {"role": "user", "content": "fix the bug", "ts": 1000},
        {"role": "assistant", "ts": 2000, "content": [
            {"type": "text", "text": "let me look"},
            {"type": "tool_use", "id": "tu1", "name": "read_file",
             "input": {"path": "a.py"}},
        ]},
        {"role": "user", "ts": 3000, "content": [
            {"type": "tool_result", "tool_use_id": "tu1", "content": "print('hi')"},
        ]},
        {"role": "assistant", "ts": 4000, "content": [
            {"type": "text", "text": "fixed it"},
        ]},
    ]
    ui = [
        {"ts": 1000, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 100, "tokensOut": 10, "cost": 0.001}'},
        {"ts": 2000, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 150, "tokensOut": 20, "cost": 0.002}'},
    ]
    tree = build_span_tree(_write_task(tmp_path / "t1", api, ui))
    assert tree is not None
    spans = tree["spans"]
    # root + 2 LLM + 1 TOOL = 4
    assert len(spans) == 4
    root = tree["root"]
    assert root["span_type"] == "CHAIN"
    assert root["parent"] is None
    assert root["metadata"]["mlflow.trace.session"] == "t1"
    llm_spans = [s for s in spans if s["span_type"] == "LLM"]
    assert len(llm_spans) == 2
    tool_spans = [s for s in spans if s["span_type"] == "TOOL"]
    assert len(tool_spans) == 1
    assert tool_spans[0]["name"] == "read_file"
    assert tool_spans[0]["parent"] is llm_spans[0]
    assert tool_spans[0]["inputs"] == {"path": "a.py"}
    assert tool_spans[0]["outputs"] == {"result": "print('hi')"}
    # real per-turn usage zipped by index
    assert llm_spans[0]["attributes"]["mlflow.chat.tokenUsage"] == {
        "input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    assert llm_spans[0]["attributes"]["mlflow.llm.cost"] == 0.001
    assert llm_spans[1]["attributes"]["mlflow.llm.cost"] == 0.002
    # diff key
    assert tree["api_msg_count"] == 4
    assert tree["last_api_ts"] == 4000
    assert tree["ui_msg_count"] == 2
    assert tree["last_ui_ts"] == 2000
    assert tree["warnings"] == []
    assert tree["skipped_blocks"] == 0


def test_build_span_tree_usage_mismatch_omits_not_misattributes(tmp_path):
    api = [
        {"role": "user", "content": "hi", "ts": 1000},
        {"role": "assistant", "ts": 2000, "content": [{"type": "text", "text": "a"}]},
        {"role": "assistant", "ts": 3000, "content": [{"type": "text", "text": "b"}]},
    ]
    ui = [
        {"ts": 1000, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 10, "tokensOut": 5, "cost": 0.001}'},
    ]
    tree = build_span_tree(_write_task(tmp_path / "t2", api, ui))
    llm_spans = [s for s in tree["spans"] if s["span_type"] == "LLM"]
    assert "mlflow.chat.tokenUsage" in llm_spans[0]["attributes"]
    assert "mlflow.chat.tokenUsage" not in (llm_spans[1]["attributes"] or {})
    assert any("usage" in w.lower() for w in tree["warnings"])


def test_build_span_tree_unknown_block_skipped_not_crash(tmp_path):
    api = [
        {"role": "user", "content": "hi", "ts": 1000},
        {"role": "assistant", "ts": 2000, "content": [
            {"type": "mystery_block", "weird": True},
            {"type": "text", "text": "ok"},
        ]},
    ]
    tree = build_span_tree(_write_task(tmp_path / "t3", api, []))
    assert tree is not None
    assert tree["skipped_blocks"] == 1
    assert any("mystery_block" in w for w in tree["warnings"])


def test_build_span_tree_condense_event_span(tmp_path):
    api = [
        {"role": "user", "content": "hi", "ts": 1000},
        {"role": "assistant", "ts": 2000, "content": [{"type": "text", "text": "a"}]},
    ]
    ui = [
        {"ts": 1500, "type": "say", "say": "condense_context",
         "contextCondense": {"newContextTokens": 5000, "cost": 0.05}},
    ]
    tree = build_span_tree(_write_task(tmp_path / "t4", api, ui))
    condense = [s for s in tree["spans"] if s["name"] == "condense_context"]
    assert len(condense) == 1
    assert condense[0]["span_type"] == "CHAIN"
    assert condense[0]["attributes"]["mlflow.llm.cost"] == 0.05
    assert condense[0]["inputs"] == {"new_context_tokens": 5000}


def test_build_span_tree_session_id_from_root_task_id(tmp_path):
    api = [{"role": "user", "content": "hi", "ts": 1000}]
    tree = build_span_tree(_write_task(
        tmp_path / "t5", api, [],
        metadata={"id": "child-1", "rootTaskId": "parent-9"}))
    assert tree["session_id"] == "parent-9"


def test_build_span_tree_no_api_history_returns_none(tmp_path):
    task_dir = tmp_path / "t6"
    task_dir.mkdir(parents=True)
    (task_dir / "task_metadata.json").write_text(json.dumps({"id": "t6"}))
    assert build_span_tree(task_dir) is None


def test_build_span_tree_middle_missing_usage_not_misattributed(tmp_path):
    """When a middle api_req_started is missing, usage must not shift to the wrong turn.

    Turn 2 (ts=4000) has no usage entry; the usage at ts=5500 belongs to
    turn 3 (ts=6000), not turn 2. Index-based zipping would misattribute
    the ts=5500 usage to turn 2.
    """
    api = [
        {"role": "user", "content": "hi", "ts": 1000},
        {"role": "assistant", "ts": 2000, "content": [{"type": "text", "text": "a"}]},
        {"role": "assistant", "ts": 4000, "content": [{"type": "text", "text": "b"}]},
        {"role": "assistant", "ts": 6000, "content": [{"type": "text", "text": "c"}]},
    ]
    # Only 2 usage entries: for turn 1 (ts~1500) and turn 3 (ts~5500).
    # Turn 2 (ts=4000) has no usage.
    ui = [
        {"ts": 1500, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 10, "tokensOut": 5, "cost": 0.001}'},
        {"ts": 5500, "type": "say", "say": "api_req_started",
         "text": '{"tokensIn": 20, "tokensOut": 10, "cost": 0.002}'},
    ]
    tree = build_span_tree(_write_task(tmp_path / "t7", api, ui))
    llm_spans = [s for s in tree["spans"] if s["span_type"] == "LLM"]
    assert len(llm_spans) == 3
    # Turn 1 gets the first usage
    assert llm_spans[0]["attributes"]["mlflow.chat.tokenUsage"] == {
        "input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    assert llm_spans[0]["attributes"]["mlflow.llm.cost"] == 0.001
    # Turn 2 gets NO usage (middle missing)
    assert "mlflow.chat.tokenUsage" not in (llm_spans[1]["attributes"] or {})
    # Turn 3 gets the second usage
    assert llm_spans[2]["attributes"]["mlflow.chat.tokenUsage"] == {
        "input_tokens": 20, "output_tokens": 10, "total_tokens": 30}
    assert llm_spans[2]["attributes"]["mlflow.llm.cost"] == 0.002
    # Warning recorded for the missing usage
    assert any("usage" in w.lower() for w in tree["warnings"])
