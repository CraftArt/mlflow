# Roo-Code MLflow Watcher — Trace Emission Design

**Date:** 2026-08-20
**Status:** Approved
**Branch:** `instrument/roocode`
**Supersedes:** summary-only logging in `instrumentation/watcher/` (kept, not replaced)

## 1. Problem

The existing watcher (`instrumentation/watcher/`) logs one MLflow **run** per Roo-Code task with 6 params, 7 metrics, and 3 raw-JSON artifacts. The MLflow UI's **Traces tab is empty** because the watcher emits no spans. The goal is to make the full Roo-Code conversation — prompts, responses, tool calls, human-in-the-loop flow, context condensation — visible in the MLflow Traces UI, with **live** snapshots as the task progresses.

### Verified facts (grounding)

- **Data source is rich.** `api_conversation_history.json` holds the full Anthropic-format conversation: `role` + `content` blocks (`text` / `tool_use` / `tool_result`), per-message `ts`, plus custom fields (`isSummary`, `condenseId`, `truncationId`, `isTruncationMarker`, `type:"reasoning"`) — see `instrumentation/Roo-Code/src/core/task-persistence/apiMessages.ts:12`.
- **Real per-turn usage exists** — in `ui_messages.json`, not the API history. Every `api_req_started` say message carries `text` = JSON with real `tokensIn`, `tokensOut`, `cacheWrites`, `cacheReads`, `cost`, `apiProtocol` — see `instrumentation/Roo-Code/packages/core/src/message-utils/consolidateTokenUsage.ts:41-64`. These align 1:1 (by order) with assistant turns in the API history.
- **Condense events carry real cost.** `condense_context` say messages carry `contextCondense: { newContextTokens, cost }` — see `consolidateTokenUsage.ts:68-69, 94-95`.
- **MLflow 3.15.1 (this repo) has the primitives.** `mlflow.tracing.fluent` exposes `start_span_no_context(name, span_type, parent_span, inputs, attributes, start_time_ns)` + `set_outputs` + `end(end_time_ns)` — the exact "reconstruct a trace from historical data" pattern used by the demo generator (`mlflow/demo/generators/traces.py:249-302, 479-540`). `SpanType` includes `LLM`, `TOOL`, `CHAIN`, `AGENT`, `TASK`. `SpanAttributeKey` includes `CHAT_USAGE`, `MODEL`, `MODEL_PROVIDER`, `LLM_COST`.
- **Traces are immutable** once spans end. There is no API to append spans to a logged trace. "Live" therefore means **re-snapshotting**: each flush logs a *new* trace containing the full span tree up to that point.
- **Sessions are a metadata key, not an entity.** `mlflow.trace.session` (`mlflow/tracing/constant.py:26`), set via `update_current_trace(session_id=...)` (`mlflow/tracing/fluent.py:1557`). `search_sessions` groups traces by that key.
- **All workspaces share one `tasks/` dir.** `getTaskDirectoryPath` = `<storageBase>/tasks/<taskId>/` (`instrumentation/Roo-Code/src/utils/storage.ts:53`); the workspace path is a field in `task_metadata.json`, not part of the path.
- **Writes are atomic-rename.** `safeWriteJson` writes a temp file then `fs.rename`s over the target (`instrumentation/Roo-Code/src/utils/safeWriteJson.ts:35`), so the file inode changes each write — the inotify event is a rename into the directory, not an in-place modify.
- **Storage path bug.** `config.py` defaults `ROO_GLOBAL_STORAGE` to `.../globalStorage/roo-cline.roo-cline`, but the actual install is `.../globalStorage/rooveterinaryinc.roo-cline`. The watcher currently watches a nonexistent directory.

## 2. Goals / Non-goals

**Goals**
- Emit a full span tree per task so the Traces tab shows the entire conversation.
- Live snapshots as the task grows (diff-based re-snapshotting).
- Real per-turn token/cost on each LLM span (from `ui_messages.json`), no fabrication.
- Context condensation visible as its own span with real cost.
- Human-in-the-loop flow (asks/says) visible alongside the API conversation.
- Keep the existing summary run (params/metrics/artifacts) unchanged.
- Fix the storage-path bug via auto-detection.

**Non-goals (YAGNI)**
- No per-span latency estimation beyond message `ts` gaps.
- No trace evaluation/scoring.
- No OTLP export.
- No changes to the Roo-Code codebase (the watcher stays a pure external consumer).

## 3. Architecture & data flow

```
watchdog event (task dir write / rename)
  → debounce (2s, unchanged)
  → flush: for each pending task dir:
      1. parse task_metadata.json + api_conversation_history.json + ui_messages.json
      2. SUMMARY RUN (existing behavior, kept):
         - task not in state → log run (params/metrics/artifacts), store run_id
         - metadata mtime changed → log a NEW summary run (existing re-log)
      3. TRACE SNAPSHOT (new, behind ROO_TRACE_ENABLED):
         - diff conversation state vs. state file
           (api_msg_count, last_api_ts, ui_msg_count, last_ui_ts)
         - if changed AND api_msg_count <= ROO_TRACE_MAX_MESSAGES
           → build span tree → log NEW trace attached to the task's run_id
         - update state file
```

Each trace snapshot is a *new* trace (immutability), but all snapshots for a task are linked to the **same summary run**: the snapshot is emitted inside `mlflow.start_run(run_id=<summary run_id>)` (resuming the run), and the MLflow tracing processor automatically stamps `TraceMetadataKey.SOURCE_RUN` onto the trace metadata when a trace is created under an active run (`mlflow/tracing/processor/base_mlflow.py:309`). Note: `start_span_no_context` has **no** `run_id` parameter — the run association comes from the active-run context, not the span API. The UI shows one run per task (params/metrics/artifacts) with a Traces tab showing the snapshot progression; the latest snapshot is the complete conversation.

**New modules** (small-file structure preserved):
- `trace_builder.py` — pure function: parsed messages → span tree. No MLflow import; unit-testable in isolation.
- `trace_logger.py` — span tree + run_id → emit via `mlflow.tracing.fluent.start_span_no_context`.
- `config.py` — path auto-detection + new env vars.
- `watcher.py` — wires the two loggers, extends state file, diff gating, initial scan.
- `parsers.py` — adds `parse_api_req_usage()` and `parse_condense_events()`.
- `mlflow_logger.py` — **untouched** (summary run stays as-is).

**Initial scan:** on startup, scan `tasks/` for task dirs modified within `ROO_INITIAL_SCAN_HOURS` (default 24h; `0` disables) and process them once, so a restart doesn't re-log all history but recent in-flight tasks are captured.

## 4. Span tree structure

Modeled on `mlflow/demo/generators/traces.py` (`start_span_no_context` + `parent_span` + `start_time_ns`/`end_time_ns`):

```
ROOT  CHAIN  "roocode-task-<id>"
│     inputs:  {messages: [first user msg]}
│     outputs: {last assistant text}
│     metadata: {session_id: <root_task_id>, workspace, mode, api_config_name}
│     start_time_ns: first message ts   end_time_ns: last message ts
│
├─ LLM  "turn-1"            (one per assistant API message)
│    inputs:  {messages: [conversation up to this turn], model: <api_config_name>}
│    outputs: {assistant text + tool_calls}
│    attributes: {CHAT_USAGE: {input_tokens, output_tokens, total_tokens},
│                 LLM_COST: <real cost from api_req_started>}
│    start_time_ns: this msg ts   end_time_ns: next msg ts (or +ε)
│    │
│    ├─ TOOL "read_file"     (one per tool_use block, child of issuing LLM turn)
│    │    inputs:  {tool input}
│    │    outputs: {tool result}
│    │
├─ LLM  "turn-2"
├─ CHAIN "condense_context" (one per condense event)
│    inputs:  {newContextTokens}
│    attributes: {LLM_COST: <real condense cost>}
├─ TOOL "execute_command"
│   ...
└─ LLM  "turn-N"  (final)
```

**Mapping from on-disk data:**
- Each `assistant` message in `api_conversation_history.json` → one **LLM span**. `content` blocks: `text` → span output; `tool_use` → child **TOOL span** (name = `tool_use.name`, input = `tool_use.input`); the matching `tool_result` (next `user` message) → that TOOL span's output.
- `ts` on each message → `start_time_ns` (×1e6). Gaps between messages → span durations.
- **Per-turn usage:** zip `api_req_started` messages (from `ui_messages.json`, in order) onto LLM spans by index → real `CHAT_USAGE` + `LLM_COST`. On count mismatch, LLM spans beyond the shorter list get no usage (warning recorded, no misattribution).
- **Condense events:** each `condense_context` say message → a **CHAIN** span named `condense_context` with real `LLM_COST` and `newContextTokens`.
- **UI-side (human-in-the-loop):** `ui_messages.json` `ask`/`say` entries → additional **CHAIN** child spans under root (e.g. `ask:followup_question`, `say:api_request_started`), so the human-in-the-loop flow is visible alongside the API conversation.
- `session_id` = `rootTaskId` (falls back to the task's own `id`) → groups parent + subtasks in the UI's session view.

## 5. Error handling, state, testing

**Error handling (fail-soft, never crash the watcher):**
- `trace_builder.py` is pure — malformed JSON, missing fields, unknown block types return a (possibly partial) span tree + a `warnings` list, never raise. Unknown content-block types are skipped and counted (`skipped_blocks: N`).
- `trace_logger.py` wraps emission in try/except; a failed snapshot logs the error and leaves the state file **unchanged** so the next flush retries. Summary run and trace snapshot are independent — a trace failure never blocks the summary run.
- Usage zip mismatch → omit usage on mismatched spans + warning.
- Visible degradation: missing expected metadata fields log a warning naming the field (no silent zeros).

**State file (extended, backward-compatible):**
```json
{
  "task-id": {
    "metadata_mtime": 1712345678.123,
    "run_id": "e6643ecd...",
    "api_msg_count": 14,
    "last_api_ts": 1712345700,
    "ui_msg_count": 30,
    "last_ui_ts": 1712345701,
    "last_trace_id": "tr-abc..."
  }
}
```
- Summary-run re-log keyed on `metadata_mtime` (existing).
- Trace re-snapshot keyed on the 4-tuple `(api_msg_count, last_api_ts, ui_msg_count, last_ui_ts)` — any change → new snapshot.
- Atomic write (tmp + `os.replace`), same as today.

**Testing (mirrors existing suite style):**
- `test_trace_builder.py` (pure, no MLflow): fixture task dirs with realistic `api_conversation_history.json` + `ui_messages.json` → assert span tree shape (root CHAIN, N LLM, M TOOL, condense span with real cost), usage zip correctness, mismatch fallback, unknown-block skipping, condense/truncation marker handling.
- `test_trace_logger.py`: mock `mlflow.start_span_no_context` → assert `span_type`, `parent_span`, `start_time_ns`/`end_time_ns`, `session_id` metadata, `CHAT_USAGE` attributes.
- `test_config.py`: auto-detect — customStoragePath set → wins; unset + `rooveterinaryinc.roo-cline/tasks/` exists → picked; env var → overrides both; nothing found → clear error.
- `test_watcher.py` additions: diff-based snapshot gating (no growth → no new trace; growth → new trace on same run_id); initial-scan window respected.
- Integration smoke test extended: after existing run assertions, assert a trace exists for the task and its root span has the expected session metadata.

## 6. Config surface

| Var | Default | Purpose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5002` | (existing) tracking endpoint |
| `ROO_MLFLOW_EXPERIMENT` | `roocode-traces` | (existing) experiment name |
| `ROO_GLOBAL_STORAGE` | auto-detect | (existing, now with fallback) explicit task-dir base |
| `ROO_WATCHER_STATE` | `<storage>/.mlflow-watcher-state.json` | (existing) state file |
| `ROO_WATCHER_DEBOUNCE` | `2.0` | (existing) flush debounce seconds |
| `ROO_INITIAL_SCAN_HOURS` | `24` | **new** — initial-scan window on startup; `0` disables |
| `ROO_TRACE_ENABLED` | `true` | **new** — kill-switch for trace emission (summary run always on) |
| `ROO_TRACE_MAX_MESSAGES` | `500` | **new** — tasks with more API messages get summary-only, no trace (bounds upload); `0` = no cap |

**Auto-detect resolution order** (`config.py`):
1. `ROO_GLOBAL_STORAGE` env var → use as-is (highest priority).
2. `roo-cline.customStoragePath` from `~/.config/Code/User/settings.json` (and workspace settings if present) → if set and contains `tasks/`, use it.
3. Scan `~/.config/Code/User/globalStorage/` for `*roo-cline*` subdirs containing `tasks/` → pick the most recently modified.
4. Nothing found → log a clear error naming the paths checked, exit non-zero (fail fast, don't watch a ghost dir).

## 7. Rollout

1. **Phase 1 — path fix + config:** auto-detect, new env vars, fail-fast. No trace code. Fixes the "watching a nonexistent dir" bug.
2. **Phase 2 — trace emission:** `trace_builder.py` + `trace_logger.py` + state-file extension + diff gating + initial scan. Behind `ROO_TRACE_ENABLED`.
3. **Phase 3 — verification:** extended smoke test, live run against `https://mlflow.infiscale.io`, confirm the Traces tab renders the full tree with real per-turn usage and condense spans.

**Files touched:**
- `instrumentation/watcher/config.py` — auto-detect + new vars
- `instrumentation/watcher/trace_builder.py` — **new**
- `instrumentation/watcher/trace_logger.py` — **new**
- `instrumentation/watcher/watcher.py` — wire trace logger, diff gating, initial scan
- `instrumentation/watcher/parsers.py` — add `parse_api_req_usage()` + `parse_condense_events()`
- `instrumentation/watcher/tests/` — new test files + extended smoke test
- `instrumentation/watcher/mlflow_logger.py` — **untouched**

## 8. Defensive requirements (from coupling-risk analysis)

- **Visible degradation, not silent:** missing metadata fields log a warning naming the field.
- **Lenient trace builder:** unknown content-block types skipped with a count, never a crash.
- **Directory-level watching:** watch the task *directory* (rename-safe), not the file.