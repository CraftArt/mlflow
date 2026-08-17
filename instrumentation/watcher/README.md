# Roo-Code → MLflow Watcher

Tails Roo-Code's on-disk task JSON files and logs each task as an MLflow run.

## Quick Start

```bash
# Install dependencies
cd instrumentation/watcher
pip install -r requirements.txt

# Run the watcher (defaults to localhost:5002)
python -m watcher

# Or with custom config:
MLFLOW_TRACKING_URI=http://mlflow.infiscale.io:5002 \
ROO_GLOBAL_STORAGE=~/.config/Code/User/globalStorage/roo-cline.roo-cline \
python -m watcher
```

## Configuration (env vars)

| Variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5002` | MLflow server URL |
| `ROO_MLFLOW_EXPERIMENT` | `roocode-traces` | MLflow experiment name |
| `ROO_GLOBAL_STORAGE` | `~/.config/Code/User/globalStorage/roo-cline.roo-cline` | Roo-Code storage root |
| `ROO_WATCHER_STATE` | `<global_storage>/.mlflow-watcher-state.json` | State file path |
| `ROO_WATCHER_DEBOUNCE` | `2.0` | Seconds to wait before processing a change |

## What Gets Logged

Per task (one MLflow run):
- **Params:** task_id, task_description, mode, workspace, api_config_name, status
- **Metrics:** tokens_in, tokens_out, cache_writes, cache_reads, total_cost, api_message_count, ui_message_count
- **Artifacts:** task_metadata.json, api_conversation_history.json, ui_messages.json

## Running Tests

```bash
cd instrumentation/watcher
python -m pytest tests/ -v
```

## Limitations

- Post-hoc only (not real-time streaming)
- One run per task (not per LLM request within a task)
- Parses Roo-Code's internal JSON schema — may break on version upgrades
- Does NOT capture the system prompt (it's not persisted to disk by Roo-Code)
- Idempotency is mtime-based: a `touch` on a task file (mtime change without content change) triggers a re-log
