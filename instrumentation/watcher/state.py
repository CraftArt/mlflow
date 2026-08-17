"""Idempotency state tracking for the watcher."""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


class WatcherState:
    """Tracks which tasks have been processed and at what mtime."""

    def __init__(self, state_file: Path):
        self._state_file = state_file
        self._data: dict[str, float] = {}

    def is_processed(self, task_id: str, mtime: float) -> bool:
        """Return True if this task was already processed at this mtime."""
        return self._data.get(task_id) == mtime

    def mark_processed(self, task_id: str, mtime: float) -> None:
        """Record that a task has been processed at the given mtime."""
        self._data[task_id] = mtime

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
