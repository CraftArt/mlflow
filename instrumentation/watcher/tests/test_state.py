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
