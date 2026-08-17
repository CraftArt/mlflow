"""Log parsed Roo-Code task data to MLflow."""

import logging
from pathlib import Path

import mlflow

from .config import WatcherConfig

logger = logging.getLogger(__name__)


def log_task_to_mlflow(run_data: dict, config: WatcherConfig) -> str:
    """
    Log a single task's data as an MLflow run.

    Args:
        run_data: Output of `extract_run_data()` — must have keys:
            task_id, params (dict[str,str]), metrics (dict[str,float]),
            artifacts (list[str]), task_dir (Path).
        config: WatcherConfig instance.

    Returns:
        The MLflow run ID.
    """
    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    task_id = run_data["task_id"]
    params: dict[str, str] = run_data["params"]
    metrics: dict[str, float] = run_data["metrics"]
    artifacts: list[str] = run_data["artifacts"]
    task_dir: Path = run_data["task_dir"]

    with mlflow.start_run(run_name=f"roocode-{task_id}") as run:
        # Log parameters
        for key, value in params.items():
            mlflow.log_param(key, str(value))

        # Log metrics
        for key, value in metrics.items():
            mlflow.log_metric(key, value)

        # Log artifacts (the raw JSON files)
        for filename in artifacts:
            artifact_path = task_dir / filename
            if artifact_path.exists():
                mlflow.log_artifact(str(artifact_path))

    logger.info("Logged task %s to MLflow run %s", task_id, run.info.run_id)
    return run.info.run_id
