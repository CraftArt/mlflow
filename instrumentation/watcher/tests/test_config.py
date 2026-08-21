import os
from pathlib import Path
from unittest.mock import patch

import pytest
from watcher.config import WatcherConfig


def test_default_config_uses_env_vars(tmp_path):
    with patch.dict(os.environ, {
        "MLFLOW_TRACKING_URI": "http://test:9999",
        "ROO_GLOBAL_STORAGE": str(tmp_path),
    }):
        cfg = WatcherConfig.from_env()
        assert cfg.tracking_uri == "http://test:9999"
        assert cfg.experiment_name == "roocode-traces"


def test_default_tracking_uri(tmp_path):
    with patch.dict(os.environ, {}, clear=True):
        # Remove MLFLOW_TRACKING_URI if set
        os.environ.pop("MLFLOW_TRACKING_URI", None)
        os.environ["ROO_GLOBAL_STORAGE"] = str(tmp_path)
        cfg = WatcherConfig.from_env()
        assert cfg.tracking_uri == "http://localhost:5002"


def test_global_storage_path_override():
    with patch.dict(os.environ, {"ROO_GLOBAL_STORAGE": "/tmp/custom-roo"}):
        cfg = WatcherConfig.from_env()
        assert cfg.global_storage_path == Path("/tmp/custom-roo")


def test_default_global_storage_path_falls_back_to_detect():
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("ROO_GLOBAL_STORAGE", None)
        from watcher import config as config_mod
        with patch.object(config_mod, "detect_global_storage", return_value=None):
            with pytest.raises(RuntimeError, match="No Roo-Code storage directory found"):
                WatcherConfig.from_env()


def test_new_fields_defaults(tmp_path):
    with patch.dict(os.environ, {}, clear=True):
        for var in ("ROO_GLOBAL_STORAGE", "ROO_INITIAL_SCAN_HOURS",
                    "ROO_TRACE_ENABLED", "ROO_TRACE_MAX_MESSAGES"):
            os.environ.pop(var, None)
        # Hermetic: pin storage so from_env() does not depend on this
        # machine's VS Code globalStorage layout.
        os.environ["ROO_GLOBAL_STORAGE"] = str(tmp_path)
        cfg = WatcherConfig.from_env()
        assert cfg.initial_scan_hours == 24.0
        assert cfg.trace_enabled is True
        assert cfg.trace_max_messages == 500


def test_new_fields_env_overrides(tmp_path):
    with patch.dict(os.environ, {
        "ROO_GLOBAL_STORAGE": str(tmp_path),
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
    # detect_global_storage checks the env var FIRST; clear it so this test
    # actually exercises the globalStorage scan branch.
    monkeypatch.delenv("ROO_GLOBAL_STORAGE", raising=False)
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
    # detect_global_storage checks the env var FIRST; clear it so this test
    # actually exercises the customStoragePath branch.
    monkeypatch.delenv("ROO_GLOBAL_STORAGE", raising=False)
    monkeypatch.setattr(config_mod, "CODE_USER_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "GLOBAL_STORAGE_DIR", tmp_path / "nope")
    found = config_mod.detect_global_storage()
    assert found == custom


def test_detect_global_storage_none_when_missing(tmp_path, monkeypatch):
    from watcher import config as config_mod
    monkeypatch.setattr(config_mod, "CODE_USER_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "GLOBAL_STORAGE_DIR", tmp_path / "nope")
    assert config_mod.detect_global_storage() is None


def test_debounce_default(tmp_path):
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("ROO_WATCHER_DEBOUNCE", None)
        os.environ["ROO_GLOBAL_STORAGE"] = str(tmp_path)
        cfg = WatcherConfig.from_env()
        assert cfg.debounce_seconds == 2.0
