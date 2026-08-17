"""Configuration for the Roo-Code MLflow watcher."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WatcherConfig:
    tracking_uri: str
    experiment_name: str
    global_storage_path: Path
    state_file: Path
    debounce_seconds: float

    @classmethod
    def from_env(cls) -> "WatcherConfig":
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5002")
        experiment_name = os.environ.get("ROO_MLFLOW_EXPERIMENT", "roocode-traces")
        global_storage = Path(
            os.environ.get(
                "ROO_GLOBAL_STORAGE",
                str(Path.home() / ".config/Code/User/globalStorage/roo-cline.roo-cline"),
            )
        )
        state_file = Path(
            os.environ.get(
                "ROO_WATCHER_STATE",
                str(global_storage / ".mlflow-watcher-state.json"),
            )
        )
        debounce = float(os.environ.get("ROO_WATCHER_DEBOUNCE", "2.0"))
        return cls(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            global_storage_path=global_storage,
            state_file=state_file,
            debounce_seconds=debounce,
        )
