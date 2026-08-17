"""CLI entry point for the Roo-Code MLflow watcher.

Usage:
    python -m watcher
    ROO_GLOBAL_STORAGE=/path/to/storage python -m watcher
"""

import logging
import signal
import sys
import time

from .config import WatcherConfig
from .watcher import TaskWatcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("roo-watcher")


def main() -> int:
    config = WatcherConfig.from_env()
    logger.info(
        "Starting Roo-Code MLflow watcher\n"
        "  Tracking URI: %s\n"
        "  Experiment:   %s\n"
        "  Watching:     %s/tasks/\n"
        "  State file:   %s",
        config.tracking_uri,
        config.experiment_name,
        config.global_storage_path,
        config.state_file,
    )

    watcher = TaskWatcher(config)
    watcher.start()

    stop_event = False

    def _signal_handler(signum, frame):
        nonlocal stop_event
        stop_event = True
        logger.info("Received signal %s, shutting down...", signum)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    try:
        while not stop_event:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        watcher.stop()
        logger.info("Watcher stopped cleanly.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
