"""Emit a built span tree to MLflow as a new trace under a given run.

The trace is emitted inside mlflow.start_run(run_id=...) so the MLflow
tracing processor stamps TraceMetadataKey.SOURCE_RUN automatically
(verified against the live server: resuming a finished run reopens it
and the emitted trace carries the sourceRun metadata).
"""

import logging

import mlflow

from .config import WatcherConfig

logger = logging.getLogger(__name__)


def log_trace_snapshot(tree: dict, config: WatcherConfig, run_id: str) -> str:
    """Emit the span tree as a new trace under the given run.

    Args:
        tree: Output of trace_builder.build_span_tree().
        config: WatcherConfig (tracking_uri + experiment_name used).
        run_id: The summary run to associate the trace with.

    Returns:
        The new trace id.

    Raises:
        Exception on MLflow failure — caller must catch and leave state
        unchanged so the next flush retries.
    """
    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    live_spans: dict[int, object] = {}  # id(span dict) -> LiveSpan

    with mlflow.start_run(run_id=run_id):
        for span in tree["spans"]:
            parent = span["parent"]
            parent_live = live_spans.get(id(parent)) if parent is not None else None
            live = mlflow.start_span_no_context(
                name=span["name"],
                span_type=span["span_type"],
                parent_span=parent_live,
                inputs=span["inputs"],
                attributes=span["attributes"],
                metadata=span["metadata"],
                start_time_ns=span["start_time_ns"],
            )
            live_spans[id(span)] = live
            if span["outputs"] is not None:
                live.set_outputs(span["outputs"])
            live.end(end_time_ns=span["end_time_ns"])

        trace_id = live_spans[id(tree["root"])].trace_id

    logger.info(
        "Logged trace snapshot %s for task %s under run %s (%d spans)",
        trace_id, tree["task_id"], run_id, len(tree["spans"]),
    )
    return trace_id
