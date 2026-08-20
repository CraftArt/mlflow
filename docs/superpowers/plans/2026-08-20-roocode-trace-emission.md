# Roo-Code MLflow Watcher — Trace Emission Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use sp-subagent-driven-development (recommended) or sp-executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Roo-Code watcher emit full MLflow traces (CHAIN root → LLM/TOOL/condense spans) with real per-turn usage, live re-snapshotting, and storage-path auto-detection — while keeping the existing summary run unchanged.

**Architecture:** A pure `trace_builder` converts parsed task files into a span-tree dict; a `trace_logger` emits it via `mlflow.start_span_no_context` inside a resumed summary run (the processor auto-stamps `SOURCE_RUN`); the watcher gates snapshots on a 4-tuple diff and does a bounded initial scan. Config auto-detects the Roo-Code storage dir.

**Tech Stack:** Python 3.10+, watchdog, mlflow 3.15.1 (this repo), pytest.

**Spec:** `docs/superpowers/specs/2026-08-20-roocode-trace-emission-design.md`

## Global Constraints

- All work happens in `instrumentation/watcher/`. No changes to the Roo-Code codebase (`instrumentation/Roo-Code/` is read-only reference).
- `mlflow_logger.py` (summary run) is **untouched** by this plan.
- Commits: DCO sign-off (`-s`), author email `code@infiscale.io` (repo-local git config already set), trailer `Co-Authored-By: infiCode <code@infiscale.io>`.
- Run tests from `instrumentation/watcher/`: `python -m pytest tests/ -v` (conftest.py adds the parent to sys.path so `import watcher` works).
- MLflow constants (verified against this repo, 3.15.1):
  - `SpanType.LLM == "LLM"`, `SpanType.TOOL == "TOOL"`, `SpanType.CHAIN == "CHAIN"` (from `mlflow.entities`)
  - `SpanAttributeKey.CHAT_USAGE == "mlflow.chat.tokenUsage"`, `.MODEL == "mlflow.llm.model"`, `.LLM_COST == "mlflow.llm.cost"` (from `mlflow.tracing.fluent`)
  - `TraceMetadataKey.TRACE_SESSION == "mlflow.trace.session"`, `.SOURCE_RUN == "mlflow.sourceRun"` (from `mlflow.tracing.constant`)
- Verified live behavior: `mlflow.start_run(run_id=<finished run>)` reopens the run; a trace emitted under it is stamped `SOURCE_RUN` automatically. `mlflow.search_traces(experiment_ids=[...], run_id=..., return_type="list")` returns `Trace` objects (default return type is pandas).
- Fail-soft: nothing in the trace path may raise out of `process_task_dir`.

---

### Task 1: Config — new env vars + storage auto-detection

**Files:**
- Modify: `instrumentation/watcher/config.py`
- Test: `instrumentation/watcher/tests/test_config.py`

**Interfaces:**
- Consumes: nothing (leaf module)
- Produces: `WatcherConfig` dataclass with new fields `initial_scan_hours: float`, `trace_enabled: bool`, `trace_max_messages: int`; `WatcherConfig.from_env()`; module-level `detect_global_storage() -> Path | None` (used by `from_env` and testable in isolation)

- [ ] **Step 1: Write the failing tests**

Append to `instrumentation/watcher/tests/test_config.py`:

```python
def test_new_fields_defaults():
    with patch.dict(os.environ, {}, clear=True):
        for var in ("ROO_GLOBAL_STORAGE", "ROO_INITIAL_SCAN_HOURS",
                    "ROO_TRACE_ENABLED", "ROO_TRACE_MAX_MESSAGES"):
            os.environ.pop(var, None)
        cfg = WatcherConfig.from_env()
        assert cfg.initial_scan_hours == 24.0
        assert cfg.trace_enabled is True
        assert cfg.trace_max_messages == 500


def test_new_fields_env_overrides():
    with patch.dict(os.environ, {
        "ROO_INITIAL_SCAN_HOURS": "0",
        "ROO_TRACE_ENABLED": "false",
        "ROO_TRACE_MAX_MESSAGES": "0",
    }):
        cfg = WatcherConfig.from_env()
        assert cfg.initial_scan_hours == 0.0
        assert cfg.trace_enabled is False
        assert cfg.trace_max_messages == 0


def test_detect_global_storage_env_wins(tmp_path):
    from watcher.config import detect_global_storage
    with patch.dict(os.environ, {"ROO_GLOBAL_STORAGE": str(tmp_path)}):
        assert detect_global_storage() == tmp_path


def test_detect_global_storage_scans_global_storage(tmp_path, monkeypatch):
    from watcher import config as config_mod
    # Build a fake globalStorage with two *roo-cline* dirs; only one has tasks/
    gs = tmp_path / "globalStorage"
    (gs / "rooveterinaryinc.roo-cline" / "tasks").mkdir(parents=True)
    (gs / "roo-cline.roo-cline" / "settings").mkdir(parents=True)
    monkeypatch.setattr(config_mod, "CODE_USER_DIR", tmp_path / "does-not-exist")
    monkeypatch.setattr(config_mod, "GLOBAL_STORAGE_DIR", gs)
    found = config_mod.detect_global_storage()
    assert found == gs / "rooveterinaryinc.roo-cline"


def test_detect_global_storage_custom_setting_wins(tmp_path, monkeypatch):
    from watcher import config as config_mod
    custom = tmp_path / "custom"
    (custom / "tasks").mkdir(parents=True)
    settings = tmp_path / "settings.json"
    settings.write_text('{"roo-cline.customStoragePath": "' + str(custom) + '"}')
    monkeypatch.setattr(config_mod, "CODE_USER_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "GLOBAL_STORAGE_DIR", tmp_path / "nope")
    found = config_mod.detect_global_storage()
    assert found == custom


def test_detect_global_storage_none_when_missing(tmp_path, monkeypatch):
    from watcher import config as config_mod
    monkeypatch.setattr(config_mod, "CODE_USER_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "GLOBAL_STORAGE_DIR", tmp_path / "nope")
    assert config_mod.detect_global_storage() is None
```

Note: the existing `test_default_global_storage_path` test (which asserts the hardcoded `roo-cline.roo-cline` default) must be **replaced** with:

```python
def test_default_global_storage_path_falls_back_to_detect():
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("ROO_GLOBAL_STORAGE", None)
        from watcher import config as config_mod
        with patch.object(config_mod, "detect_global_storage", return_value=None):
            with pytest.raises(RuntimeError, match="No Roo-Code storage directory found"):
                WatcherConfig.from_env()
```

(add `import pytest` at the top of the test file if not present.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd instrumentation/watcher && python -m pytest tests/test_config.py -v`
Expected: FAIL — `AttributeError: ... has no field 'initial_scan_hours'` / `ImportError: cannot import name 'detect_global_storage'`

- [ ] **Step 3: Implement**

Replace `instrumentation/watcher/config.py` with:

```python
"""Configuration for the Roo-Code MLflow watcher."""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# VS Code user dir and the globalStorage dir under it. Module-level names so
# tests can monkeypatch them.
CODE_USER_DIR = Path.home() / ".config/Code/User"
GLOBAL_STORAGE_DIR = CODE_USER_DIR / "globalStorage"


def _read_custom_storage_path() -> str | None:
    """Read roo-cline.customStoragePath from VS Code user settings, if set."""
    settings = CODE_USER_DIR / "settings.json"
    if not settings.exists():
        return None
    try:
        data = json.loads(settings.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Could not parse %s: %s", settings, e)
        return None
    value = data.get("roo-cline.customStoragePath")
    if isinstance(value, str) and value:
        return value
    return None


def detect_global_storage() -> Path | None:
    """Resolve the Roo-Code storage base directory.

    Resolution order:
    1. ROO_GLOBAL_STORAGE env var (explicit override).
    2. roo-cline.customStoragePath from VS Code user settings, if it contains tasks/.
    3. Most recently modified *roo-cline* subdir of globalStorage/ containing tasks/.
    Returns None if nothing is found.
    """
    env = os.environ.get("ROO_GLOBAL_STORAGE")
    if env:
        return Path(env)

    custom = _read_custom_storage_path()
    if custom:
        candidate = Path(custom)
        if (candidate / "tasks").is_dir():
            return candidate
        logger.warning("customStoragePath %s has no tasks/ dir; ignoring", custom)

    if GLOBAL_STORAGE_DIR.is_dir():
        candidates = [
            d for d in GLOBAL_STORAGE_DIR.iterdir()
            if d.is_dir() and "roo-cline" in d.name and (d / "tasks").is_dir()
        ]
        if candidates:
            newest = max(candidates, key=lambda d: d.stat().st_mtime)
            logger.info("Auto-detected Roo-Code storage: %s", newest)
            return newest

    return None


@dataclass
class WatcherConfig:
    tracking_uri: str
    experiment_name: str
    global_storage_path: Path
    state_file: Path
    debounce_seconds: float
    initial_scan_hours: float
    trace_enabled: bool
    trace_max_messages: int

    @classmethod
    def from_env(cls) -> "WatcherConfig":
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5002")
        experiment_name = os.environ.get("ROO_MLFLOW_EXPERIMENT", "roocode-traces")

        global_storage = detect_global_storage()
        if global_storage is None:
            raise RuntimeError(
                "No Roo-Code storage directory found. Set ROO_GLOBAL_STORAGE, "
                "or set roo-cline.customStoragePath in VS Code settings, "
                f"or install Roo-Code under {GLOBAL_STORAGE_DIR}."
            )
        state_file = Path(
            os.environ.get(
                "ROO_WATCHER_STATE",
                str(global_storage / ".mlflow-watcher-state.json"),
            )
        )
        debounce = float(os.environ.get("ROO_WATCHER_DEBOUNCE", "2.0"))
        initial_scan_hours = float(os.environ.get("ROO_INITIAL_SCAN_HOURS", "24"))
        trace_enabled = os.environ.get("ROO_TRACE_ENABLED", "true").lower() != "false"
        trace_max_messages = int(os.environ.get("ROO_TRACE_MAX_MESSAGES", "500"))
        return cls(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            global_storage_path=global_storage,
            state_file=state_file,
            debounce_seconds=debounce,
            initial_scan_hours=initial_scan_hours,
            trace_enabled=trace_enabled,
            trace_max_messages=trace_max_messages,
        )
```

- [ ] **Step 4: Fix the two existing test call-sites that construct `WatcherConfig` positionally/by-keyword without the new fields**

In `instrumentation/watcher/tests/test_watcher.py`, the `_make_config` helper (lines 10-17) must become:

```python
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
```

In `instrumentation/watcher/tests/test_integration_smoke.py`, the `WatcherConfig(...)` construction (lines 79-85) must add the same three new kwargs (`initial_scan_hours=0.1`, `trace_enabled=True`, `trace_max_messages=500`).

Also check `tests/test_main.py` and `tests/test_mlflow_logger.py` for `WatcherConfig(` constructions and add the three kwargs wherever the dataclass is constructed directly.

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd instrumentation/watcher && python -m pytest tests/ -v`
Expected: all PASS (the old `test_default_global_storage_path` is replaced; all other existing tests still pass)

- [ ] **Step 6: Commit**

```bash
git add instrumentation/watcher/config.py instrumentation/watcher/tests/
git commit -s -m "feat(instrumentation): auto-detect Roo-Code storage + trace config vars

Co-Authored-By: infiCode <code@infiscale.io>"
```

---

### Task 2: Parsers — per-turn usage + condense events from ui_messages.json

**Files:**
- Modify: `instrumentation/watcher/parsers.py`
- Test: `instrumentation/watcher/tests/test_parsers.py`

**Interfaces:**
- Consumes: `parse_ui_messages(path)` (existing)
- Produces:
  - `parse_api_req_usage(ui_messages: list[dict]) -> list[dict]` — returns a list, one entry per `api_req_started` say message, in file order. Each entry: `{"tokens_in": float, "tokens_out": float, "cost": float, "ts": int}`. Unparseable `text` JSON is skipped (not an error).
  - `parse_condense_events(ui_messages: list[dict]) -> list[dict]` — one entry per `condense_context` say message: `{"cost": float, "new_context_tokens": int, "ts": int}`.

- [ ] **Step 1: Write the failing tests**

Append to `instrumentation/watcher/tests/test_parsers.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd instrumentation/watcher && python -m pytest tests/test_parsers.py -v -k "api_req_usage or condense"`
Expected: FAIL with `ImportError: cannot import name 'parse_api_req_usage'`

- [ ] **Step 3: Implement**

Append to `instrumentation/watcher/parsers.py`:

```python
def parse_api_req_usage(ui_messages: list[dict]) -> list[dict]:
    """Extract per-turn token/cost from api_req_started say messages.

    Each api_req_started message's `text` field is JSON with real
    tokensIn/tokensOut/cost (see Roo-Code consolidateTokenUsage.ts).
    Returns one entry per such message, in file order. Unparseable text
    is skipped.
    """
    out: list[dict] = []
    for msg in ui_messages:
        if msg.get("type") != "say" or msg.get("say") != "api_req_started":
            continue
        text = msg.get("text")
        if not isinstance(text, str):
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        out.append({
            "tokens_in": float(parsed.get("tokensIn", 0) or 0),
            "tokens_out": float(parsed.get("tokensOut", 0) or 0),
            "cost": float(parsed.get("cost", 0) or 0),
            "ts": int(msg.get("ts", 0) or 0),
        })
    return out


def parse_condense_events(ui_messages: list[dict]) -> list[dict]:
    """Extract context-condensation events with their real cost.

    condense_context say messages carry contextCondense: {newContextTokens, cost}.
    """
    out: list[dict] = []
    for msg in ui_messages:
        if msg.get("type") != "say" or msg.get("say") != "condense_context":
            continue
        cc = msg.get("contextCondense") or {}
        out.append({
            "cost": float(cc.get("cost", 0) or 0),
            "new_context_tokens": int(cc.get("newContextTokens", 0) or 0),
            "ts": int(msg.get("ts", 0) or 0),
        })
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd instrumentation/watcher && python -m pytest tests/test_parsers.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add instrumentation/watcher/parsers.py instrumentation/watcher/tests/test_parsers.py
git commit -s -m "feat(instrumentation): parse per-turn usage and condense events

Co-Authored-By: infiCode <code@infiscale.io>"
```

---

### Task 3: trace_builder — pure span-tree construction

**Files:**
- Create: `instrumentation/watcher/trace_builder.py`
- Test: `instrumentation/watcher/tests/test_trace_builder.py`

**Interfaces:**
- Consumes: `parse_api_messages`, `parse_ui_messages`, `parse_api_req_usage`, `parse_condense_events` (from `watcher.parsers`)
- Produces: `build_span_tree(task_dir: Path) -> SpanTree | None` where `SpanTree` is a dict:
  ```python
  {
    "task_id": str,
    "session_id": str,          # rootTaskId or task id
    "root": Span,               # the root CHAIN span
    "spans": list[Span],        # ALL spans incl. root, in emission order (parents before children)
    "warnings": list[str],
    "skipped_blocks": int,
    "api_msg_count": int,
    "last_api_ts": int,
    "ui_msg_count": int,
    "last_ui_ts": int,
  }
  ```
  and `Span` is a dict:
  ```python
  {
    "name": str,
    "span_type": str,           # "CHAIN" | "LLM" | "TOOL"
    "parent": Span | None,      # reference to parent Span dict (root has None)
    "inputs": dict | None,
    "outputs": dict | None,
    "attributes": dict | None,
    "metadata": dict | None,    # root only (session id etc.)
    "start_time_ns": int,
    "end_time_ns": int,
  }
  ```
  Returns `None` if `api_conversation_history.json` is missing/unparseable (nothing to trace).

- [ ] **Step 1: Write the failing tests**

Create `instrumentation/watcher/tests/test_trace_builder.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd instrumentation/watcher && python -m pytest tests/test_trace_builder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'watcher.trace_builder'`

- [ ] **Step 3: Implement**

Create `instrumentation/watcher/trace_builder.py`:

```python
"""Build an MLflow span tree from a Roo-Code task directory.

Pure module: no MLflow import. Input is parsed JSON, output is a plain
dict tree that trace_logger emits.
"""

import logging
from pathlib import Path

from .parsers import (
    parse_api_messages,
    parse_condense_events,
    parse_task_metadata,
    parse_ui_messages,
)

logger = logging.getLogger(__name__)

NS_PER_MS = 1_000_000
EPSILON_NS = 1_000_000  # 1ms minimum span duration


def _ts_ns(ts_ms) -> int:
    try:
        return int(float(ts_ms)) * NS_PER_MS
    except (TypeError, ValueError):
        return 0


def _span(name, span_type, parent=None, inputs=None, outputs=None,
          attributes=None, metadata=None, start_ns=0, end_ns=0) -> dict:
    return {
        "name": name,
        "span_type": span_type,
        "parent": parent,
        "inputs": inputs,
        "outputs": outputs,
        "attributes": attributes,
        "metadata": metadata,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
    }


def build_span_tree(task_dir: Path) -> dict | None:
    """Build the span tree for one task dir. Returns None if there is no
    parseable api_conversation_history.json."""
    metadata = parse_task_metadata(task_dir / "task_metadata.json")
    if metadata is None:
        return None
    api_msgs = parse_api_messages(task_dir / "api_conversation_history.json")
    if api_msgs is None:
        return None
    ui_msgs = parse_ui_messages(task_dir / "ui_messages.json") or []

    task_id = str(metadata.get("id", task_dir.name))
    session_id = str(metadata.get("rootTaskId") or task_id)
    model = str(metadata.get("apiConfigName", ""))

    warnings: list[str] = []
    skipped_blocks = 0

    usages = _parse_usage_safe(task_dir, ui_msgs, warnings)
    condenses = _parse_condense_safe(task_dir, ui_msgs, warnings)

    # --- root span ---
    first_ts = _ts_ns(api_msgs[0].get("ts")) if api_msgs else 0
    last_ts = _ts_ns(api_msgs[-1].get("ts")) if api_msgs else 0
    first_user = _first_user_text(api_msgs)
    last_assistant = _last_assistant_text(api_msgs)
    root = _span(
        f"roocode-task-{task_id}",
        "CHAIN",
        inputs={"messages": [{"role": "user", "content": first_user}]},
        outputs=(
            {"choices": [{"message": {"role": "assistant", "content": last_assistant}}]}
            if last_assistant else None
        ),
        metadata={
            "mlflow.trace.session": session_id,
            "mlflow.roocode.workspace": str(metadata.get("workspace", "")),
            "mlflow.roocode.mode": str(metadata.get("mode", "")),
            "mlflow.roocode.api_config_name": model,
        },
        start_ns=first_ts,
        end_ns=max(last_ts, first_ts + EPSILON_NS),
    )
    spans = [root]

    # --- LLM + TOOL spans, one LLM per assistant message ---
    assistant_msgs = [m for m in api_msgs if m.get("role") == "assistant"]
    for i, msg in enumerate(assistant_msgs):
        start_ns = _ts_ns(msg.get("ts"))
        next_ts = _ts_ns(assistant_msgs[i + 1].get("ts")) if i + 1 < len(assistant_msgs) else 0
        end_ns = next_ts if next_ts > start_ns else start_ns + EPSILON_NS

        text_parts = []
        tool_calls = []
        for block in msg.get("content") or []:
            if not isinstance(block, dict):
                skipped_blocks += 1
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(block)
            else:
                skipped_blocks += 1
                warnings.append(f"skipped unknown content block type {btype!r}")

        llm_inputs = {
            "messages": _conversation_up_to(api_msgs, msg),
            "model": model,
        }
        outputs = {}
        if text_parts:
            outputs["text"] = "\n".join(text_parts)
        if tool_calls:
            outputs["tool_calls"] = [
                {"id": b.get("id"), "name": b.get("name"), "input": b.get("input")}
                for b in tool_calls
            ]

        attributes = {"mlflow.llm.model": model}
        if i < len(usages):
            u = usages[i]
            attributes["mlflow.chat.tokenUsage"] = {
                "input_tokens": int(u["tokens_in"]),
                "output_tokens": int(u["tokens_out"]),
                "total_tokens": int(u["tokens_in"] + u["tokens_out"]),
            }
            attributes["mlflow.llm.cost"] = u["cost"]
        else:
            warnings.append(
                f"no api_req_started usage for LLM turn {i + 1}; "
                "omitting token/cost attributes"
            )

        llm = _span(
            f"turn-{i + 1}",
            "LLM",
            parent=root,
            inputs=llm_inputs,
            outputs=outputs or None,
            attributes=attributes,
            start_ns=start_ns,
            end_ns=end_ns,
        )
        spans.append(llm)

        # TOOL children: match tool_use blocks to tool_result blocks
        for block in tool_calls:
            tool_name = str(block.get("name", "tool"))
            tool_input = block.get("input")
            result = _find_tool_result(api_msgs, block.get("id"))
            tool = _span(
                tool_name,
                "TOOL",
                parent=llm,
                inputs=tool_input,
                outputs={"result": result} if result is not None else None,
                start_ns=start_ns,
                end_ns=end_ns,
            )
            spans.append(tool)

    # --- condense spans (interleaved by ts, children of root) ---
    for c in condenses:
        c_start = _ts_ns(c["ts"])
        spans.append(_span(
            "condense_context",
            "CHAIN",
            parent=root,
            inputs={"new_context_tokens": c["new_context_tokens"]},
            attributes={"mlflow.llm.cost": c["cost"]},
            start_ns=c_start,
            end_ns=c_start + EPSILON_NS,
        ))

    # --- UI-side human-in-the-loop spans (children of root) ---
    for m in ui_msgs:
        mtype = m.get("type")
        label = m.get("say") or m.get("ask")
        if mtype not in ("say", "ask") or not label:
            continue
        if label in ("api_req_started", "condense_context"):
            continue  # already represented
        text = m.get("text")
        ui_span = _span(
            f"{mtype}:{label}",
            "CHAIN",
            parent=root,
            inputs={"text": text} if isinstance(text, str) else None,
            start_ns=_ts_ns(m.get("ts")),
            end_ns=_ts_ns(m.get("ts")) + EPSILON_NS,
        )
        spans.append(ui_span)

    last_api_ts = int(api_msgs[-1].get("ts", 0) or 0) if api_msgs else 0
    last_ui_ts = int(ui_msgs[-1].get("ts", 0) or 0) if ui_msgs else 0

    return {
        "task_id": task_id,
        "session_id": session_id,
        "root": root,
        "spans": spans,
        "warnings": warnings,
        "skipped_blocks": skipped_blocks,
        "api_msg_count": len(api_msgs),
        "last_api_ts": last_api_ts,
        "ui_msg_count": len(ui_msgs),
        "last_ui_ts": last_ui_ts,
    }


def _parse_usage_safe(task_dir: Path, ui_msgs: list[dict], warnings: list[str]) -> list[dict]:
    from .parsers import parse_api_req_usage
    try:
        return parse_api_req_usage(ui_msgs)
    except Exception as e:  # defensive: never crash the builder
        warnings.append(f"failed to parse api_req usage: {e}")
        return []


def _parse_condense_safe(task_dir: Path, ui_msgs: list[dict], warnings: list[str]) -> list[dict]:
    try:
        return parse_condense_events(ui_msgs)
    except Exception as e:
        warnings.append(f"failed to parse condense events: {e}")
        return []


def _first_user_text(api_msgs: list[dict]) -> str:
    for m in api_msgs:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and b.get("type") == "text":
                    return str(b.get("text", ""))
    return ""


def _last_assistant_text(api_msgs: list[dict]) -> str:
    for m in reversed(api_msgs):
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(b.get("text", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            if parts:
                return "\n".join(parts)
    return ""


def _conversation_up_to(api_msgs: list[dict], up_to_msg: dict) -> list[dict]:
    """The conversation as the LLM saw it: all messages up to and including
    the given assistant message, in OpenAI-ish message form."""
    out = []
    for m in api_msgs:
        role = m.get("role")
        content = m.get("content")
        if role == "user" and isinstance(content, str):
            out.append({"role": "user", "content": content})
        elif role == "user" and isinstance(content, list):
            texts = [
                str(b.get("content", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "tool_result"
            ]
            if texts:
                out.append({"role": "tool", "content": "\n".join(texts)})
        elif role == "assistant":
            texts = [
                str(b.get("text", ""))
                for b in (content if isinstance(content, list) else [])
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            tools = [
                {"id": b.get("id"), "name": b.get("name"), "input": b.get("input")}
                for b in (content if isinstance(content, list) else [])
                if isinstance(b, dict) and b.get("type") == "tool_use"
            ]
            entry = {"role": "assistant", "content": "\n".join(texts) or None}
            if tools:
                entry["tool_calls"] = tools
            out.append(entry)
        if m is up_to_msg:
            break
    return out


def _find_tool_result(api_msgs: list[dict], tool_use_id) -> str | None:
    if not tool_use_id:
        return None
    for m in api_msgs:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if (isinstance(b, dict) and b.get("type") == "tool_result"
                    and b.get("tool_use_id") == tool_use_id):
                c = b.get("content")
                if isinstance(c, str):
                    return c
                if isinstance(c, list):
                    parts = [
                        str(x.get("text", ""))
                        for x in c
                        if isinstance(x, dict) and x.get("type") == "text"
                    ]
                    return "\n".join(parts)
                return str(c)
    return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd instrumentation/watcher && python -m pytest tests/test_trace_builder.py -v`
Expected: all 6 PASS

- [ ] **Step 5: Run the full suite (regression check)**

Run: `cd instrumentation/watcher && python -m pytest tests/ -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add instrumentation/watcher/trace_builder.py instrumentation/watcher/tests/test_trace_builder.py
git commit -s -m "feat(instrumentation): pure span-tree builder for Roo-Code tasks

Co-Authored-By: infiCode <code@infiscale.io>"
```

---

### Task 4: trace_logger — emit the span tree to MLflow

**Files:**
- Create: `instrumentation/watcher/trace_logger.py`
- Test: `instrumentation/watcher/tests/test_trace_logger.py`

**Interfaces:**
- Consumes: `SpanTree` dict from `watcher.trace_builder.build_span_tree`; `WatcherConfig`
- Produces: `log_trace_snapshot(tree: dict, config: WatcherConfig, run_id: str) -> str` — emits the tree as a new MLflow trace under the given (resumed) run; returns the trace id. Raises on MLflow failure (caller catches).

- [ ] **Step 1: Write the failing tests**

Create `instrumentation/watcher/tests/test_trace_logger.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd instrumentation/watcher && python -m pytest tests/test_trace_logger.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'watcher.trace_logger'`

- [ ] **Step 3: Implement**

Create `instrumentation/watcher/trace_logger.py`:

```python
"""Emit a built span tree to MLflow as a new trace under a given run.

The trace is emitted inside mlflow.start_run(run_id=...) so the MLflow
tracing processor stamps TraceMetadataKey.SOURCE_RUN automatically
(verified against the live server: resuming a finished run reopens it
and the emitted trace carries the sourceRun metadata).
"""

import logging

import mlflow

from .config import WatcherConfig

logger = logging.getLogger(__name__)


def log_trace_snapshot(tree: dict, config: WatcherConfig, run_id: str) -> str:
    """Emit the span tree as a new trace under the given run.

    Args:
        tree: Output of trace_builder.build_span_tree().
        config: WatcherConfig (tracking_uri + experiment_name used).
        run_id: The summary run to associate the trace with.

    Returns:
        The new trace id.

    Raises:
        Exception on MLflow failure — caller must catch and leave state
        unchanged so the next flush retries.
    """
    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    live_spans: dict[int, object] = {}  # id(span dict) -> LiveSpan

    with mlflow.start_run(run_id=run_id):
        for span in tree["spans"]:
            parent = span["parent"]
            parent_live = live_spans.get(id(parent)) if parent is not None else None
            live = mlflow.start_span_no_context(
                name=span["name"],
                span_type=span["span_type"],
                parent_span=parent_live,
                inputs=span["inputs"],
                attributes=span["attributes"],
                metadata=span["metadata"],
                start_time_ns=span["start_time_ns"],
            )
            live_spans[id(span)] = live
            if span["outputs"] is not None:
                live.set_outputs(span["outputs"])
            live.end(end_time_ns=span["end_time_ns"])

        trace_id = live_spans[id(tree["root"])].trace_id

    logger.info(
        "Logged trace snapshot %s for task %s under run %s (%d spans)",
        trace_id, tree["task_id"], run_id, len(tree["spans"]),
    )
    return trace_id
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd instrumentation/watcher && python -m pytest tests/test_trace_logger.py -v`
Expected: both PASS

- [ ] **Step 5: Commit**

```bash
git add instrumentation/watcher/trace_logger.py instrumentation/watcher/tests/test_trace_logger.py
git commit -s -m "feat(instrumentation): emit span trees as MLflow traces under a run

Co-Authored-By: infiCode <code@infiscale.io>"
```

---

### Task 5: State — extend with run_id + snapshot diff key

**Files:**
- Modify: `instrumentation/watcher/state.py`
- Test: `instrumentation/watcher/tests/test_state.py`

**Interfaces:**
- Consumes: nothing
- Produces (additions to `WatcherState`; existing `is_processed`/`mark_processed`/`save`/`load` unchanged):
  - `get_run_id(task_id: str) -> str | None`
  - `set_run_id(task_id: str, run_id: str) -> None`
  - `snapshot_key(task_id: str) -> tuple | None` — returns `(api_msg_count, last_api_ts, ui_msg_count, last_ui_ts)` or None
  - `set_snapshot_key(task_id: str, key: tuple) -> None`
  - `last_trace_id(task_id: str) -> str | None`
  - `set_last_trace_id(task_id: str, trace_id: str) -> None`
  - Backward compat: old state files (task_id → float mtime) still load; `is_processed` keeps working on them.

- [ ] **Step 1: Write the failing tests**

Append to `instrumentation/watcher/tests/test_state.py`:

```python
def test_run_id_roundtrip(tmp_path):
    from watcher.state import WatcherState
    s = WatcherState(tmp_path / "state.json")
    assert s.get_run_id("t1") is None
    s.set_run_id("t1", "run-abc")
    assert s.get_run_id("t1") == "run-abc"
    s.save()
    s2 = WatcherState(tmp_path / "state.json")
    s2.load()
    assert s2.get_run_id("t1") == "run-abc"


def test_snapshot_key_roundtrip(tmp_path):
    from watcher.state import WatcherState
    s = WatcherState(tmp_path / "state.json")
    assert s.snapshot_key("t1") is None
    s.set_snapshot_key("t1", (4, 4000, 9, 5000))
    assert s.snapshot_key("t1") == (4, 4000, 9, 5000)
    s.save()
    s2 = WatcherState(tmp_path / "state.json")
    s2.load()
    assert s2.snapshot_key("t1") == (4, 4000, 9, 5000)


def test_last_trace_id_roundtrip(tmp_path):
    from watcher.state import WatcherState
    s = WatcherState(tmp_path / "state.json")
    s.set_last_trace_id("t1", "tr-1")
    s.set_last_trace_id("t1", "tr-2")
    assert s.last_trace_id("t1") == "tr-2"


def test_legacy_state_file_still_loads(tmp_path):
    import json
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({"old-task": 1712345678.5}))
    from watcher.state import WatcherState
    s = WatcherState(state_file)
    s.load()
    assert s.is_processed("old-task", 1712345678.5) is True
    assert s.get_run_id("old-task") is None
    assert s.snapshot_key("old-task") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd instrumentation/watcher && python -m pytest tests/test_state.py -v -k "run_id or snapshot or trace_id or legacy"`
Expected: FAIL with `AttributeError: 'WatcherState' object has no attribute 'get_run_id'`

- [ ] **Step 3: Implement**

Replace `instrumentation/watcher/state.py` with:

```python
"""Idempotency state tracking for the watcher."""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


class WatcherState:
    """Tracks which tasks have been processed and at what mtime.

    State shape (per task id):
        {"mtime": float, "run_id": str, "snapshot": [api_n, last_api_ts,
         ui_n, last_ui_ts], "last_trace_id": str}
    Legacy files (task_id -> float mtime) load fine and behave as
    mtime-only entries.
    """

    def __init__(self, state_file: Path):
        self._state_file = state_file
        self._data: dict = {}

    # --- internal: normalize an entry to a dict ---
    def _entry(self, task_id: str) -> dict:
        e = self._data.get(task_id)
        if isinstance(e, dict):
            return e
        return {}

    def _mtime(self, task_id: str) -> float | None:
        e = self._data.get(task_id)
        if isinstance(e, (int, float)):  # legacy
            return float(e)
        if isinstance(e, dict):
            return e.get("mtime")
        return None

    # --- summary-run idempotency (existing behavior) ---
    def is_processed(self, task_id: str, mtime: float) -> bool:
        return self._mtime(task_id) == mtime

    def mark_processed(self, task_id: str, mtime: float) -> None:
        e = self._entry(task_id)
        e["mtime"] = mtime
        self._data[task_id] = e

    # --- run association ---
    def get_run_id(self, task_id: str) -> str | None:
        return self._entry(task_id).get("run_id")

    def set_run_id(self, task_id: str, run_id: str) -> None:
        e = self._entry(task_id)
        e["run_id"] = run_id
        self._data[task_id] = e

    # --- trace snapshot diff key ---
    def snapshot_key(self, task_id: str) -> tuple | None:
        raw = self._entry(task_id).get("snapshot")
        if isinstance(raw, list) and len(raw) == 4:
            return tuple(raw)
        return None

    def set_snapshot_key(self, task_id: str, key: tuple) -> None:
        e = self._entry(task_id)
        e["snapshot"] = list(key)
        self._data[task_id] = e

    # --- last trace id (audit) ---
    def last_trace_id(self, task_id: str) -> str | None:
        return self._entry(task_id).get("last_trace_id")

    def set_last_trace_id(self, task_id: str, trace_id: str) -> None:
        e = self._entry(task_id)
        e["last_trace_id"] = trace_id
        self._data[task_id] = e

    def save(self) -> None:
        """Persist state to disk atomically.

        Writes to a temp file first, then os.replace()s it into place so a
        crash mid-write can never leave a truncated state file behind.
        """
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_file.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f)
        os.replace(tmp, self._state_file)

    def load(self) -> None:
        """Load state from disk. Silently starts fresh on corruption."""
        if not self._state_file.exists():
            return
        try:
            with open(self._state_file, "r", encoding="utf-8") as f:
                self._data = json.load(f)
            if not isinstance(self._data, dict):
                raise ValueError("state file is not a JSON object")
        except (json.JSONDecodeError, OSError, ValueError) as e:
            logger.warning("Corrupt state file %s: %s. Starting fresh.", self._state_file, e)
            self._data = {}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd instrumentation/watcher && python -m pytest tests/test_state.py -v`
Expected: all PASS (including pre-existing tests)

- [ ] **Step 5: Commit**

```bash
git add instrumentation/watcher/state.py instrumentation/watcher/tests/test_state.py
git commit -s -m "feat(instrumentation): extend watcher state with run_id and snapshot key

Co-Authored-By: infiCode <code@infiscale.io>"
```

---

### Task 6: Watcher — wire trace emission, diff gating, initial scan

**Files:**
- Modify: `instrumentation/watcher/watcher.py`
- Test: `instrumentation/watcher/tests/test_watcher.py`

**Interfaces:**
- Consumes: `build_span_tree` (Task 3), `log_trace_snapshot` (Task 4), extended `WatcherState` (Task 5), `WatcherConfig.trace_enabled/trace_max_messages/initial_scan_hours` (Task 1)
- Produces: `TaskWatcher.process_task_dir(task_dir)` (same signature, now also emits trace snapshots); `TaskWatcher.initial_scan()` (new, called from `start()`)

- [ ] **Step 1: Write the failing tests**

Append to `instrumentation/watcher/tests/test_watcher.py`:

```python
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
def test_process_task_dir_trace_failure_does_not_block_summary(mock_log, mock_trace, tmp_path):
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd instrumentation/watcher && python -m pytest tests/test_watcher.py -v`
Expected: NEW tests FAIL (`AttributeError: ... has no attribute 'initial_scan'`, `log_trace_snapshot` not patched target, etc.); old tests still pass

- [ ] **Step 3: Implement**

Modify `instrumentation/watcher/watcher.py`:

(a) Update imports (top of file):

```python
import logging
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from .config import WatcherConfig
from .mlflow_logger import log_task_to_mlflow
from .parsers import extract_run_data
from .state import WatcherState
from .trace_builder import build_span_tree
from .trace_logger import log_trace_snapshot
```

(b) In `TaskWatcher.start()`, add the initial scan after the observer starts (after the `logger.info("Watching ...")` line):

```python
        self.initial_scan()
```

(c) Add `initial_scan()` method to `TaskWatcher` (after `stop()`):

```python
    def initial_scan(self) -> None:
        """One-time scan of pre-existing task dirs on startup.

        Only tasks whose metadata was modified within
        config.initial_scan_hours are processed, so a restart does not
        re-log the entire history. No-op when initial_scan_hours == 0.
        """
        if self.config.initial_scan_hours <= 0:
            return
        tasks_dir = self.config.global_storage_path / "tasks"
        if not tasks_dir.is_dir():
            return
        cutoff = time.time() - self.config.initial_scan_hours * 3600
        for task_dir in sorted(tasks_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            metadata = task_dir / METADATA_FILE
            if not metadata.exists():
                continue
            try:
                if metadata.stat().st_mtime >= cutoff:
                    self.process_task_dir(task_dir)
            except Exception:
                logger.exception("Initial scan failed for %s", task_dir)
        logger.info("Initial scan complete")
```

(d) Replace the body of `process_task_dir` with:

```python
    def process_task_dir(self, task_dir: Path) -> None:
        """
        Core processing: parse task dir, check idempotency, log to MLflow.

        Uses the mtime of task_metadata.json as the version stamp for the
        summary run. Trace snapshots are gated separately on a conversation
        diff key (see _maybe_log_trace_snapshot).

        The entire body is wrapped in a catch-all guard: this method runs on
        the flush thread, and any uncaught exception (TOCTOU race on the
        metadata file, state-file corruption, MLflow errors, ...) would
        silently kill the thread and stop all logging forever.
        """
        try:
            metadata_path = task_dir / METADATA_FILE
            if not metadata_path.exists():
                return

            mtime = metadata_path.stat().st_mtime
            task_id = task_dir.name

            already_processed = self._state.is_processed(task_id, mtime)

            if not already_processed:
                run_data = extract_run_data(task_dir)
                if run_data is None:
                    logger.warning("Could not extract run data for task %s", task_id)
                    return
                try:
                    log_task_to_mlflow(run_data, self.config)
                    self._state.mark_processed(task_id, mtime)
                    self._state.save()
                    logger.info("Processed task %s → MLflow", task_id)
                except Exception:
                    logger.exception("Failed to log task %s to MLflow", task_id)
                    return

            self._maybe_log_trace_snapshot(task_dir, task_id)
        except Exception:
            logger.exception("Unhandled error while processing task dir %s", task_dir)

    def _maybe_log_trace_snapshot(self, task_dir: Path, task_id: str) -> None:
        """Emit a new trace snapshot if the conversation grew since last time.

        Fail-soft: any error is logged and the state is left unchanged so the
        next flush retries. Never raises.
        """
        if not self.config.trace_enabled:
            return
        try:
            tree = build_span_tree(task_dir)
            if tree is None:
                return
            if (self.config.trace_max_messages > 0
                    and tree["api_msg_count"] > self.config.trace_max_messages):
                logger.info(
                    "Task %s has %d API messages (> %d cap); skipping trace snapshot",
                    task_id, tree["api_msg_count"], self.config.trace_max_messages,
                )
                return

            key = (tree["api_msg_count"], tree["last_api_ts"],
                   tree["ui_msg_count"], tree["last_ui_ts"])
            if self._state.snapshot_key(task_id) == key:
                return  # no growth

            run_id = self._state.get_run_id(task_id)
            if run_id is None:
                # Summary run was never logged (e.g. trace-only initial scan
                # edge case). Create one now so the trace has a home.
                run_data = extract_run_data(task_dir)
                if run_data is None:
                    return
                import mlflow
                mlflow.set_tracking_uri(self.config.tracking_uri)
                mlflow.set_experiment(self.config.experiment_name)
                with mlflow.start_run(run_name=f"roocode-{task_id}") as run:
                    for k, v in run_data["params"].items():
                        mlflow.log_param(k, str(v))
                    for k, v in run_data["metrics"].items():
                        mlflow.log_metric(k, v)
                run_id = run.info.run_id
                self._state.set_run_id(task_id, run_id)

            trace_id = log_trace_snapshot(tree, self.config, run_id=run_id)
            self._state.set_snapshot_key(task_id, key)
            self._state.set_last_trace_id(task_id, trace_id)
            self._state.save()
            for w in tree["warnings"]:
                logger.warning("Task %s: %s", task_id, w)
        except Exception:
            logger.exception("Failed to log trace snapshot for task %s", task_id)
```

(e) The summary run's `run_id` must be recorded in state. `log_task_to_mlflow` currently returns the run id but the watcher discards it. In `process_task_dir`, change:

```python
                try:
                    log_task_to_mlflow(run_data, self.config)
```
to:
```python
                try:
                    run_id = log_task_to_mlflow(run_data, self.config)
                    self._state.set_run_id(task_id, run_id)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd instrumentation/watcher && python -m pytest tests/ -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add instrumentation/watcher/watcher.py instrumentation/watcher/tests/test_watcher.py
git commit -s -m "feat(instrumentation): wire trace snapshots with diff gating and initial scan

Co-Authored-By: infiCode <code@infiscale.io>"
```

---

### Task 7: Integration smoke test — assert the trace lands in MLflow

**Files:**
- Modify: `instrumentation/watcher/tests/test_integration_smoke.py`

**Interfaces:**
- Consumes: everything from Tasks 1-6
- Produces: an extended end-to-end test (manual run, requires live MLflow)

- [ ] **Step 1: Extend the smoke test**

In `instrumentation/watcher/tests/test_integration_smoke.py`, replace the `roo_storage` fixture's `api_conversation_history.json` / `ui_messages.json` writes with a real conversation, and append a trace assertion at the end of `test_smoke_end_to_end`:

Replace the two `write_text` lines (45-50) with:

```python
    (tasks_dir / "api_conversation_history.json").write_text(
        json.dumps([
            {"role": "user", "content": "hello", "ts": 1000},
            {"role": "assistant", "ts": 2000, "content": [
                {"type": "text", "text": "hi there"},
            ]},
        ])
    )
    (tasks_dir / "ui_messages.json").write_text(
        json.dumps([
            {"ts": 1000, "type": "say", "say": "api_req_started",
             "text": '{"tokensIn": 100, "tokensOut": 50, "cost": 0.005}'},
        ])
    )
```

Append after the idempotency assertions (line 104):

```python
    # Verify a trace snapshot was emitted and linked to the run
    exp = mlflow.get_experiment_by_name("roocode-smoke-test")
    traces = mlflow.search_traces(
        experiment_ids=[exp.experiment_id],
        run_id=run["run_id"],
        return_type="list",
    )
    assert len(traces) >= 1, "No trace found for the run"
    trace = traces[0]
    span_names = [s.name for s in trace.data.spans]
    assert "roocode-task-smoke-test-task" in span_names
    assert "turn-1" in span_names
    md = trace.info.request_metadata or {}
    assert md.get("mlflow.trace.session") == "smoke-test-task"
    assert md.get("mlflow.sourceRun") == run["run_id"]
```

- [ ] **Step 2: Run the smoke test against the live server**

Run:
```bash
cd instrumentation/watcher && \
MLFLOW_TRACKING_URI=https://mlflow.infiscale.io \
ROO_MLFLOW_EXPERIMENT=roocode-smoke-test \
python -m pytest tests/test_integration_smoke.py -v -s
```
Expected: PASS (1 passed). If the server is unreachable the test skips (existing behavior).

- [ ] **Step 3: Run the full suite**

Run: `cd instrumentation/watcher && python -m pytest tests/ -v`
Expected: all PASS

- [ ] **Step 4: Commit**

```bash
git add instrumentation/watcher/tests/test_integration_smoke.py
git commit -s -m "test(instrumentation): assert trace snapshot in integration smoke test

Co-Authored-By: infiCode <code@infiscale.io>"
```

---

### Task 8: Live verification + README update

**Files:**
- Modify: `instrumentation/watcher/README.md`

**Interfaces:**
- Consumes: everything
- Produces: documented, verified feature

- [ ] **Step 1: Live end-to-end check**

Create a realistic fake task and run the watcher for ~15s:

```bash
cd instrumentation/watcher
STORAGE=$(mktemp -d)
mkdir -p "$STORAGE/tasks/live-verify"
python - <<'EOF'
import json, time, pathlib
d = pathlib.Path("$STORAGE".replace("$STORAGE", __import__("os").environ["STORAGE"])) / "tasks" / "live-verify"
d.mkdir(parents=True, exist_ok=True)
now = int(time.time() * 1000)
(d / "task_metadata.json").write_text(json.dumps({
    "id": "live-verify", "task": "verify trace emission", "mode": "code",
    "workspace": "/tmp", "apiConfigName": "qwen3.8", "status": "completed",
    "tokensIn": 1200, "tokensOut": 300, "cacheWrites": 0, "cacheReads": 100,
    "totalCost": 0.03, "ts": now, "number": 1}))
(d / "api_conversation_history.json").write_text(json.dumps([
    {"role": "user", "content": "add a retry loop", "ts": now - 5000},
    {"role": "assistant", "ts": now - 3000, "content": [
        {"type": "text", "text": "I'll read the file first"},
        {"type": "tool_use", "id": "tu1", "name": "read_file", "input": {"path": "app.py"}}]},
    {"role": "user", "ts": now - 2000, "content": [
        {"type": "tool_result", "tool_use_id": "tu1", "content": "def main(): pass"}]},
    {"role": "assistant", "ts": now - 1000, "content": [
        {"type": "text", "text": "Done, added the retry loop."}]}]))
(d / "ui_messages.json").write_text(json.dumps([
    {"ts": now - 5000, "type": "say", "say": "api_req_started",
     "text": '{"tokensIn": 600, "tokensOut": 100, "cost": 0.01}'},
    {"ts": now - 1000, "type": "say", "say": "api_req_started",
     "text": '{"tokensIn": 600, "tokensOut": 200, "cost": 0.02}'},
]))
print("task written to", d)
EOF
export STORAGE
MLFLOW_TRACKING_URI=https://mlflow.infiscale.io \
ROO_MLFLOW_EXPERIMENT=roocode-live-test \
ROO_GLOBAL_STORAGE="$STORAGE" \
ROO_INITIAL_SCAN_HOURS=1 \
timeout 20 python -m watcher; true
```

Then verify in the UI: open `https://mlflow.infiscale.io/#/experiments` → `roocode-live-test` → Traces tab. Expected: a trace named `roocode-task-live-verify` with spans `roocode-task-live-verify` (CHAIN) → `turn-1` (LLM) → `read_file` (TOOL) → `turn-2` (LLM), real token usage on both LLM spans, session `live-verify`.

- [ ] **Step 2: Update README.md**

Append a "Traces" section to `instrumentation/watcher/README.md` documenting:
- What is emitted (span tree shape, real per-turn usage from `api_req_started`, condense spans, UI-side spans, session = rootTaskId)
- The new env vars (`ROO_INITIAL_SCAN_HOURS`, `ROO_TRACE_ENABLED`, `ROO_TRACE_MAX_MESSAGES`) and the auto-detect resolution order
- The re-snapshot model (each snapshot is a new trace; latest = full conversation; old snapshots are history)
- The caveat that resuming a finished run reopens it (run status flips to RUNNING while a snapshot is emitted, then back to FINISHED)

- [ ] **Step 3: Run the full suite one final time**

Run: `cd instrumentation/watcher && python -m pytest tests/ -v`
Expected: all PASS

- [ ] **Step 4: Commit**

```bash
git add instrumentation/watcher/README.md
git commit -s -m "docs(instrumentation): document trace emission in watcher README

Co-Authored-By: infiCode <code@infiscale.io>"
```

---

## Self-Review

**Spec coverage:**
- §3 architecture (summary run kept, trace snapshot diff-gated, initial scan) → Tasks 6, 7 ✓
- §4 span tree (CHAIN root, LLM/TOOL/condense/UI spans, usage zip, session_id) → Task 3 ✓
- §5 error handling (fail-soft, independent, mismatch fallback, visible degradation) → Tasks 3, 4, 6 ✓; state extension → Task 5 ✓; tests → all tasks ✓
- §6 config (3 new vars, auto-detect order, fail-fast) → Task 1 ✓
- §7 rollout phases → Task 1 (phase 1), Tasks 2-6 (phase 2), Tasks 7-8 (phase 3) ✓
- §8 defensive requirements → visible degradation: Task 3 warnings; lenient builder: Task 3 unknown-block skip; directory-level watching: the existing handler already watches the tasks dir recursively and keys on `task_metadata.json` name — rename-safe because a rename INTO the dir fires `on_created`/`on_modified` for the new path. No change needed; noted here.

**Placeholder scan:** none — every step has concrete code.

**Type consistency:** `build_span_tree` returns the `SpanTree` dict consumed by `log_trace_snapshot(tree, config, run_id)`; `WatcherState` methods used in Task 6 match Task 5 definitions; `WatcherConfig` fields used in Task 6 match Task 1. `log_task_to_mlflow` already returns `str` (run id) — Task 6(e) relies on that existing return value.
