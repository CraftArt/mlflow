import os
from pathlib import Path
from unittest.mock import patch

from watcher.config import WatcherConfig


def test_default_config_uses_env_vars():
    with patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "http://test:9999"}):
        cfg = WatcherConfig.from_env()
        assert cfg.tracking_uri == "http://test:9999"
        assert cfg.experiment_name == "roocode-traces"


def test_default_tracking_uri():
    with patch.dict(os.environ, {}, clear=True):
        # Remove MLFLOW_TRACKING_URI if set
        os.environ.pop("MLFLOW_TRACKING_URI", None)
        cfg = WatcherConfig.from_env()
        assert cfg.tracking_uri == "http://localhost:5002"


def test_global_storage_path_override():
    with patch.dict(os.environ, {"ROO_GLOBAL_STORAGE": "/tmp/custom-roo"}):
        cfg = WatcherConfig.from_env()
        assert cfg.global_storage_path == Path("/tmp/custom-roo")


def test_default_global_storage_path():
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("ROO_GLOBAL_STORAGE", None)
        cfg = WatcherConfig.from_env()
        expected = Path.home() / ".config/Code/User/globalStorage/roo-cline.roo-cline"
        assert cfg.global_storage_path == expected


def test_debounce_default():
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("ROO_WATCHER_DEBOUNCE", None)
        cfg = WatcherConfig.from_env()
        assert cfg.debounce_seconds == 2.0
