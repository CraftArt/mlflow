# Roo-Code → MLflow Watcher

Tails Roo-Code's on-disk task JSON files and logs each task as an MLflow run,
plus an MLflow **trace** (span tree) of the full conversation.

## Quick Start

```bash
# Install dependencies
cd instrumentation/watcher
pip install -r requirements.txt

# Run the watcher (defaults to localhost:5002)
python -m watcher

# Or with custom config:
MLFLOW_TRACKING_URI=https://mlflow.infiscale.io \
ROO_GLOBAL_STORAGE=~/.config/Code/User/globalStorage/roo-cline.roo-cline \
python -m watcher
```

> **Reaching the server:** if your MLflow server runs behind a proxy with
> host validation (e.g. `MLFLOW_SERVER_ALLOWED_HOSTS`), use the proxy domain
> (`https://mlflow.infiscale.io`) as the tracking URI. Direct
> `http://localhost:5002` / `http://127.0.0.1:5002` is rejected with
> 403 "Invalid Host header" because the port is part of the `Host` header and
> a bare-host allowlist entry can never match it.

## Configuration (env vars)

| Variable | Default | Description |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5002` | MLflow server URL |
| `ROO_MLFLOW_EXPERIMENT` | `roocode-traces` | MLflow experiment name |
| `ROO_GLOBAL_STORAGE` | auto-detected (see below) | Roo-Code storage root |
| `ROO_WATCHER_STATE` | `<global_storage>/.mlflow-watcher-state.json` | State file path |
| `ROO_WATCHER_DEBOUNCE` | `2.0` | Seconds to wait before processing a change |
| `ROO_INITIAL_SCAN_HOURS` | `24` | On startup, one-time scan of pre-existing task dirs whose `task_metadata.json` was modified within this many hours. `0` disables the scan. |
| `ROO_TRACE_ENABLED` | `true` | Emit trace snapshots alongside the summary run. Set `false` to disable. |
| `ROO_TRACE_MAX_MESSAGES` | `500` | Skip trace snapshots for tasks with more API messages than this cap. `0` = no cap. |

### Storage auto-detection

When `ROO_GLOBAL_STORAGE` is not set, the watcher resolves the Roo-Code
storage directory in this order:

1. `ROO_GLOBAL_STORAGE` env var (explicit override).
2. `roo-cline.customStoragePath` from VS Code user settings
   (`~/.config/Code/User/settings.json`), if it contains a `tasks/` dir.
3. The most recently modified `*roo-cline*` subdir of
   `~/.config/Code/User/globalStorage/` that contains a `tasks/` dir.

If none is found, the watcher fails fast with a `RuntimeError` telling you
which of the three to set.

## What Gets Logged

Per task (one MLflow run):
- **Params:** task_id, task_description, mode, workspace, api_config_name, status
- **Metrics:** tokens_in, tokens_out, cache_writes, cache_reads, total_cost, api_message_count, ui_message_count
- **Artifacts:** task_metadata.json, api_conversation_history.json, ui_messages.json

## Traces

In addition to the summary run, the watcher emits an MLflow **trace**
(snapshot) of the task's conversation, attached to the summary run.

### Span tree shape

```
roocode-task-{task_id}            (CHAIN, root)
├── turn-1                        (LLM)   one per assistant message
│   ├── read_file                 (TOOL)  one per tool_use block
│   └── ...
├── turn-2                        (LLM)
│   └── ...
├── condense_context              (CHAIN) one per context-condense event
└── say:{label} / ask:{label}    (CHAIN) UI-side human-in-the-loop messages
```

- **Root** (`roocode-task-{task_id}`, CHAIN): inputs = first user message,
  outputs = last assistant text. Metadata carries
  `mlflow.trace.session` (= `rootTaskId`, falling back to the task id),
  `mlflow.roocode.workspace`, `mlflow.roocode.mode`,
  `mlflow.roocode.api_config_name`.
- **LLM turns** (`turn-N`): one per assistant message. Inputs = the
  conversation as the model saw it (up to and including that message) plus
  the model name; outputs = text and/or `tool_calls`. Real per-turn token
  usage and cost are attached from the matching `api_req_started` UI message
  (`mlflow.chat.tokenUsage`, `mlflow.llm.cost`), matched by timestamp within
  a 1s window. Caveat: if a request fails and is retried within ~1s, two
  `api_req_started` messages exist for one assistant turn and the earliest
  (failed) attempt's usage may be attributed to the turn.
- **TOOL spans**: one per `tool_use` block, named after the tool, with the
  tool input and the matching `tool_result` as outputs.
- **Condense spans** (`condense_context`, CHAIN): one per context-condense
  event, with the new context token count and cost.
- **UI-side spans** (`say:{label}` / `ask:{label}`, CHAIN): human-in-the-loop
  messages from `ui_messages.json` (excluding `api_req_started` and
  `condense_context`, which are already represented).

Unknown content block types are skipped with a warning (visible degradation,
never a crash).

### Re-snapshot model (diff-gated)

- Each snapshot is a **new trace**; the latest snapshot is the full
  conversation so far, and older snapshots are history.
- A new snapshot is emitted only when the conversation **grew** since the
  last one (gated on a diff key of API/UI message counts + last timestamps).
  An unchanged task produces no new trace.
- The trace is attached to the summary run via
  `mlflow.start_run(run_id=...)`, so MLflow stamps
  `mlflow.sourceRun` automatically.
- **Caveat:** resuming a finished run reopens it — the run's status flips to
  `RUNNING` while a snapshot is emitted, then back to `FINISHED`.

### Verifying traces in the MLflow UI

1. Open `<tracking_uri>/#/experiments` → your experiment (default
   `roocode-traces`).
2. Select the run, then open the **Traces** tab (or the experiment-level
   Traces view).
3. Expected: a trace named `roocode-task-{task_id}` with the span tree above,
   real token usage on the LLM spans, and session = the task's `rootTaskId`.

## Running Tests

```bash
cd instrumentation/watcher
python -m pytest tests/ -v
```

The integration smoke test (`tests/test_integration_smoke.py`) requires a
live MLflow server:

```bash
MLFLOW_TRACKING_URI=https://mlflow.infiscale.io \
python -m pytest tests/test_integration_smoke.py -v -s
```

It skips if the server is unreachable and fails if the server rejects
requests (e.g. a 403 host-validation error).

## Limitations

- Legacy tasks (state files predating trace emission) store only an mtime,
  with no `run_id`. When traces first turn on for such a task, the trace gate
  has no run to attach to and creates a **fresh summary run** to host the
  trace — so a task that already has a summary run from the old watcher gets
  a second run.
- Post-hoc only (not real-time streaming)
- One summary run per task; traces are snapshots of the conversation
- Parses Roo-Code's internal JSON schema — may break on version upgrades
- Does NOT capture the system prompt (it's not persisted to disk by Roo-Code)
- Idempotency is mtime-based: a `touch` on a task file (mtime change without
  content change) triggers a re-log
- Trace export is asynchronous (MLflow's `AsyncTraceExportQueue`), so a trace
  may take a moment to appear in the UI after the run is logged
