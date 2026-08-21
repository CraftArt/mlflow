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
