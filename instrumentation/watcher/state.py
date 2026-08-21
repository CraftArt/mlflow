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
        if isinstance(e, (int, float)):
            # Legacy scalar entry: seed the mtime so the new dict-based
            # setters (set_run_id / set_snapshot_key / set_last_trace_id)
            # preserve it. Without this, a setter would replace the scalar
            # with a dict lacking "mtime", and the next flush would see no
            # mtime and re-log the task as a NEW summary run.
            return {"mtime": float(e)}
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
