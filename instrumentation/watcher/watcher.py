"""File watcher that monitors Roo-Code task directories and logs to MLflow."""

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

logger = logging.getLogger(__name__)

METADATA_FILE = "task_metadata.json"


class _TaskDirHandler(FileSystemEventHandler):
    """Watchdog handler that debounces and dispatches task dir changes."""

    def __init__(self, watcher: "TaskWatcher"):
        super().__init__()
        self._watcher = watcher
        self._pending: dict[str, float] = {}
        self._lock = threading.Lock()

    def on_modified(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.name != METADATA_FILE:
            return
        task_dir = path.parent
        task_id = task_dir.name
        with self._lock:
            self._pending[task_id] = time.time()

    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.name != METADATA_FILE:
            return
        task_dir = path.parent
        task_id = task_dir.name
        with self._lock:
            self._pending[task_id] = time.time()

    def flush(self, force: bool = False):
        """Process pending task dirs.

        By default only processes tasks that have been quiet for
        debounce_seconds. With force=True the debounce age is ignored, so
        shutdown can flush tasks that completed moments ago.
        """
        now = time.time()
        with self._lock:
            ready = {
                tid: ts
                for tid, ts in self._pending.items()
                if force or now - ts >= self._watcher.config.debounce_seconds
            }
            for tid in ready:
                del self._pending[tid]

        for task_id in ready:
            task_dir = self._watcher.config.global_storage_path / "tasks" / task_id
            if task_dir.exists():
                self._watcher.process_task_dir(task_dir)


class TaskWatcher:
    """Watches Roo-Code task directories and logs changes to MLflow."""

    def __init__(self, config: WatcherConfig):
        self.config = config
        self._state = WatcherState(config.state_file)
        self._state.load()
        self._observer: Observer | None = None
        self._handler: _TaskDirHandler | None = None
        self._flush_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        """Start watching the tasks directory."""
        tasks_dir = self.config.global_storage_path / "tasks"
        tasks_dir.mkdir(parents=True, exist_ok=True)

        self._handler = _TaskDirHandler(self)
        self._observer = Observer()
        self._observer.schedule(self._handler, str(tasks_dir), recursive=True)
        self._observer.start()
        logger.info("Watching %s for task changes", tasks_dir)

        self.initial_scan()

        # Periodic flush thread
        self._flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()

    def stop(self) -> None:
        """Stop watching and flush remaining events."""
        if self._observer:
            self._observer.stop()
            self._observer.join()
        # Stop the flush thread BEFORE flushing so it cannot race with
        # handler.flush() on the non-thread-safe WatcherState.
        self._stop_event.set()
        if self._flush_thread:
            self._flush_thread.join()
            self._flush_thread = None
        if self._handler:
            self._handler.flush(force=True)
        logger.info("Watcher stopped")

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

    def _flush_loop(self) -> None:
        """Periodically flush pending events until stop() is called."""
        while not self._stop_event.wait(1.0):
            if self._handler:
                self._handler.flush()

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
                    run_id = log_task_to_mlflow(run_data, self.config)
                    self._state.set_run_id(task_id, run_id)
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
