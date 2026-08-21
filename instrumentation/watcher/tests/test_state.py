from pathlib import Path

from watcher.state import WatcherState


def test_initial_state_is_empty(tmp_path: Path):
    state = WatcherState(tmp_path / "state.json")
    assert state.is_processed("task-1", 1000.0) is False


def test_mark_and_check_processed(tmp_path: Path):
    state = WatcherState(tmp_path / "state.json")
    state.mark_processed("task-1", 1000.0)
    assert state.is_processed("task-1", 1000.0) is True


def test_different_mtime_triggers_reprocess(tmp_path: Path):
    state = WatcherState(tmp_path / "state.json")
    state.mark_processed("task-1", 1000.0)
    # Same task, newer mtime → should reprocess
    assert state.is_processed("task-1", 2000.0) is False


def test_persistence_roundtrip(tmp_path: Path):
    state_file = tmp_path / "state.json"
    state = WatcherState(state_file)
    state.mark_processed("task-1", 1000.0)
    state.mark_processed("task-2", 2000.0)
    state.save()

    # Load in a new instance
    state2 = WatcherState(state_file)
    state2.load()
    assert state2.is_processed("task-1", 1000.0) is True
    assert state2.is_processed("task-2", 2000.0) is True
    assert state2.is_processed("task-3", 3000.0) is False


def test_corrupt_state_file(tmp_path: Path):
    state_file = tmp_path / "state.json"
    state_file.write_text("not valid json{{{")
    state = WatcherState(state_file)
    state.load()
    # Should not crash; should start fresh
    assert state.is_processed("task-1", 1000.0) is False


def test_valid_json_wrong_shape_state_file(tmp_path: Path):
    state_file = tmp_path / "state.json"
    state_file.write_text("[1, 2, 3]")
    state = WatcherState(state_file)
    state.load()
    # Valid JSON but not a dict: should recover to a fresh empty state
    assert state.is_processed("task-1", 1000.0) is False


def test_zero_byte_state_file_loads_fresh(tmp_path: Path):
    """A 0-byte state file (e.g. truncated by a crash) must load as fresh state."""
    state_file = tmp_path / "state.json"
    state_file.write_text("")
    state = WatcherState(state_file)
    state.load()
    assert state.is_processed("task-1", 1000.0) is False


def test_save_is_atomic_and_leaves_no_temp_file(tmp_path: Path):
    """save() must write via a temp file and leave no .tmp behind."""
    state_file = tmp_path / "state.json"
    state = WatcherState(state_file)
    state.mark_processed("task-1", 1000.0)
    state.save()
    assert state_file.exists()
    assert not state_file.with_suffix(".tmp").exists()
    # Roundtrip still works
    state2 = WatcherState(state_file)
    state2.load()
    assert state2.is_processed("task-1", 1000.0) is True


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


def test_legacy_scalar_mtime_preserved_by_setters(tmp_path):
    """Legacy state files store a scalar mtime per task. The new dict-based
    setters (set_run_id / set_snapshot_key / set_last_trace_id) must preserve
    that mtime, otherwise the task is re-logged as a NEW summary run on the
    next flush after an upgrade.
    """
    import json
    state_file = tmp_path / "state.json"
    state_file.write_text(json.dumps({"old-task": 1712345678.5}))
    from watcher.state import WatcherState
    s = WatcherState(state_file)
    s.load()
    # Setters must not drop the legacy mtime.
    s.set_run_id("old-task", "run-abc")
    s.set_snapshot_key("old-task", (4, 4000, 9, 5000))
    s.set_last_trace_id("old-task", "tr-1")
    # The mtime must survive so is_processed still holds.
    assert s.is_processed("old-task", 1712345678.5) is True
    # And the new fields are present.
    assert s.get_run_id("old-task") == "run-abc"
    assert s.snapshot_key("old-task") == (4, 4000, 9, 5000)
    assert s.last_trace_id("old-task") == "tr-1"
