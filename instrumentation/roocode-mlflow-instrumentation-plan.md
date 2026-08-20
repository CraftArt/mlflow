# Instrumenting Roo-Code with MLflow — Plan

> Goal: give you a real view into every prompt, response, tool call, and internal
> LLM mechanism in the Roo-Code extension, and pipe it into the MLflow stack you
> already run at `mlflow.infiscale.io` (Postgres + RustFS, port 5002).

---

## 1. What I found (fact-checked against the source)

### 1.1 The single LLM choke point

Every chat completion in Roo-Code funnels through one abstract method:

- [`BaseProvider.createMessage(systemPrompt, messages, metadata)`](instrumentation/Roo-Code/src/api/providers/base-provider.ts:14)
  returns an `ApiStream` = `AsyncGenerator<ApiStreamChunk>`.

There is exactly **one call site** for the main task loop:

- [`Task.attemptApiRequest()` → `this.api.createMessage(...)`](instrumentation/Roo-Code/src/core/task/Task.ts:4278)

The stream yields typed chunks ([`stream.ts`](instrumentation/Roo-Code/src/api/transform/stream.ts:3)):
`text`, `reasoning`, `usage` (inputTokens / outputTokens / cacheWrite / cacheRead /
reasoningTokens / **totalCost**), `tool_call` / `tool_call_start` / `tool_call_delta` /
`tool_call_end`, `error`.

**This is the seam.** If you wrap `createMessage` (or the call site at `Task.ts:4278`),
you capture 100% of the main-loop prompts, responses, tool calls, tokens, and cost.

### 1.2 The other LLM call sites ("every internal mechanism")

The main loop is not the only place Roo-Code talks to an LLM. To truly see *every*
mechanism, instrument these too:

| Mechanism | Where | Notes |
|---|---|---|
| Main task loop | [`Task.ts:4278`](instrumentation/Roo-Code/src/core/task/Task.ts:4278) | The big one. |
| Context condense / summarization | [`core/condense/index.ts`](instrumentation/Roo-Code/src/core/condense/index.ts) | `summarizeConversation()` — a separate LLM call that rewrites history. |
| Prompt enhancement | [`core/webview/messageEnhancer.ts`](instrumentation/Roo-Code/src/core/webview/messageEnhancer.ts) | "Enhance prompt" button — another completion. |
| Subtask delegation | child `Task` instances | Same `createMessage` path; parent/child `taskId` links them. |
| Code-index embeddings | [`services/code-index/embedders/*`](instrumentation/Roo-Code/src/services/code-index/embedders) | Embedding calls (not chat) — separate provider path. |
| System prompt build | [`Task.getSystemPrompt()`](instrumentation/Roo-Code/src/core/task/Task.ts:3744) | Not an LLM call, but it's the *input* you want to capture. |
| Environment details | `getEnvironmentDetails()` in `Task.ts` | Injected into every user turn — part of the real prompt. |

All chat calls (main loop, condense, enhance, subtasks) go through `BaseProvider.createMessage`,
so **one wrapper covers them all** if you hook at the provider level rather than the call site.
The embedders are the only path that bypasses it.

### 1.3 Roo-Code already writes the raw record to disk (critical finding)

You do **not** need to invent a capture mechanism. Roo-Code already persists, per task:

- `api_conversation_history.json` — the full Anthropic-format message array actually sent to the API
  ([`GlobalFileNames.apiConversationHistory`](instrumentation/Roo-Code/src/shared/globalFileNames.ts:2),
  written by [`saveApiMessages`](instrumentation/Roo-Code/src/core/task-persistence/apiMessages.ts:40))
- `ui_messages.json` — the ClineMessage UI record (says/asks, tool results, cost)
  ([`saveTaskMessages`](instrumentation/Roo-Code/src/core/task-persistence/taskMessages.ts:52))
- `task_metadata.json` / `history_item.json` — token usage, cost, model, mode, status

Location: `<globalStoragePath>/tasks/<taskId>/`
([`getTaskDirectoryPath`](instrumentation/Roo-Code/src/utils/storage.ts:53)).
For a VS Code extension that's under the extension's global storage, i.e.
`~/.config/Code/User/globalStorage/roo-cline.roo-cline/tasks/<taskId>/` (path varies by host).

**This changes the problem.** You can start seeing data *today* with zero code changes to Roo-Code.

### 1.4 The existing telemetry seam

Roo-Code has a pluggable telemetry interface:

- [`TelemetryService`](instrumentation/Roo-Code/packages/telemetry/src/TelemetryService.ts) with
  `register(client)` — multiple clients can be registered.
- [`BaseTelemetryClient`](instrumentation/Roo-Code/packages/telemetry/src/BaseTelemetryClient.ts)
  is the interface to implement.
- [`PostHogTelemetryClient`](instrumentation/Roo-Code/packages/telemetry/src/PostHogTelemetryClient.ts)
  is the shipped impl (analytics, not local).
- Registered in [`extension.ts`](instrumentation/Roo-Code/src/extension.ts:138).
- The LLM-completion hook already exists:
  [`Task.ts:3151` → `TelemetryService.instance.captureLlmCompletion(taskId, {...})`](instrumentation/Roo-Code/src/core/task/Task.ts:3151)
  fires with token counts + cost after each request.

**Caveat (fact-check):** `captureLlmCompletion` carries *usage/cost*, not necessarily the full
prompt/response text. So the telemetry seam is great for metrics, weak for "show me the actual
prompt and tool calls." Don't assume it gives you the text — verify before relying on it.

### 1.5 The MLflow side is ready for this

Your MLflow server accepts OTLP traces natively:

- OTLP endpoint path is [`/v1/traces`](mlflow/tracing/utils/otlp.py:20).
- [`mlflow.otel`](mlflow/otel/__init__.py:1) forwards any OTel span to the backend and auto-translates
  it. It ships translators for **OpenInference**, **GenAI semconv**, Langfuse, Vercel AI, etc.
  ([`translation/__init__.py`](mlflow/tracing/otel/translation/__init__.py:15)).

**Implication:** if Roo-Code emits OpenTelemetry spans using OpenInference / GenAI semantic
conventions (`gen_ai.request.model`, `gen_ai.prompt`, `gen_ai.completion`, token usage, cost),
MLflow renders them as proper LLM traces in the UI — no custom MLflow code needed.

---

## 2. The honest framing: three strategies, not one

You asked "how can I instrument this." There are three genuinely different answers, and picking
the wrong one wastes a day. Be explicit about which you want.

### Strategy C — Out-of-process watcher (zero code change) ⭐ start here
A Python sidecar tails the on-disk `api_conversation_history.json` / `ui_messages.json` /
`task_metadata.json` and logs each task to MLflow as a run (params = model/provider/mode,
metrics = tokens/cost, artifacts = the full JSON).

- **Pros:** zero risk to the extension, no rebuild, works with the *released* extension, you see
  the exact bytes sent to the API today.
- **Cons:** post-hoc (not real-time), you're parsing Roo-Code's internal JSON schema (breaks on
  version bumps), one "run" per task not per request, you must locate `globalStoragePath`.

### Strategy A — In-process OTel spans (the end state) ⭐ the "right" answer
Add `@opentelemetry/sdk-trace-node` + OTLP-HTTP exporter to the extension. Wrap
`BaseProvider.createMessage` to emit one span per LLM request with OpenInference/GenAI attributes
(model, full prompt, full completion, tool calls, tokens, cost, latency). Export to
`http://<mlflow-host>:5002/v1/traces`.

- **Pros:** real-time, per-request granularity, token/cost as first-class metrics, native MLflow
  trace UI, captures *every* call site (main loop + condense + enhance + subtasks) because they
  all hit `createMessage`.
- **Cons:** you modify Roo-Code source, add deps, rebuild the extension; OTel in a VS Code
  extension host is a bit heavy; you must keep the span code from breaking the request path.

### Strategy B — Pluggable `MlflowTelemetryClient` (middle path)
Implement `MlflowTelemetryClient extends BaseTelemetryClient`, register it in `extension.ts`,
forward `captureLlmCompletion` to MLflow.

- **Pros:** uses the designed seam, minimal code, no heavy deps.
- **Cons:** only carries usage/cost (likely not full prompt/response text) — so it does **not**
  satisfy your stated need to "see the prompts and responses and tool calls." Weaker than A for
  your actual goal.

### Recommendation
**Do C now** (30 min, zero risk, validates the data model and gets you into MLflow today).
**Then build A** as the durable solution. **Skip B** unless you specifically want the
PostHog-shaped metrics and not the raw text.

---

## 3. Data model (what lands in MLflow)

Per LLM request (Strategy A span, or Strategy C per-task run):

- **Params:** `model`, `provider`, `api_protocol`, `mode`, `task_id`, `parent_task_id`,
  `system_prompt` (or its hash + length), `n_tools_offered`, `n_messages_in_history`.
- **Metrics:** `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`,
  `reasoning_tokens`, `total_cost`, `latency_ms`, `ttft_ms` (time to first chunk).
- **Events / structured:** tool calls (name + args), errors.
- **Artifacts / span body:** full prompt (system + history + env details), full completion,
  raw `api_conversation_history.json`.

Experiment naming: `roocode-<provider>-<model>` so runs group cleanly.

---

## 4. Exact instrumentation points

### Strategy C (watcher) — no Roo-Code edits
1. Locate `globalStoragePath` (extension global storage dir).
2. Watch `tasks/*/api_conversation_history.json`, `ui_messages.json`, `task_metadata.json`.
3. On change, parse + `mlflow.start_run()` → `log_param` / `log_metric` / `log_artifact`.
4. Point `MLFLOW_TRACKING_URI` at `http://mlflow.infiscale.io:5002` (or `http://localhost:5002`).

### Strategy A (OTel in extension) — Roo-Code edits
1. `pnpm add @opentelemetry/sdk-trace-node @opentelemetry/exporter-trace-otlp-http`
   (in the extension package).
2. New module `src/observability/mlflowTracer.ts`: init `NodeTracerProvider` +
   `BatchSpanProcessor` + `OTLPTraceExporter` → `http://<host>:5002/v1/traces`.
3. Wrap [`BaseProvider.createMessage`](instrumentation/Roo-Code/src/api/providers/base-provider.ts:14):
   start a span, iterate the returned `ApiStream`, accumulate text/tool/usage chunks, set
   OpenInference/GenAI attributes, end the span. Return the (re-wrapped) stream unchanged to the
   caller so behavior is identical.
4. Gate behind an env var / setting (`ROO_MLFLOW_TRACE=1` + `ROO_MLFLOW_ENDPOINT`) so it's off by default.
5. Rebuild the extension (`pnpm build` / your dev workflow) and reload the VS Code window.

### Strategy B (telemetry client) — Roo-Code edits
1. New `MlflowTelemetryClient extends BaseTelemetryClient` overriding `captureLlmCompletion`.
2. `TelemetryService.instance.register(new MlflowTelemetryClient())` in [`extension.ts`](instrumentation/Roo-Code/src/extension.ts:138).
3. Verify what `captureLlmCompletion` actually carries before assuming it has prompt text.

---

## 5. Risks / what could go wrong

- **C:** Roo-Code's JSON schema is internal and changes between releases — your parser will break
  silently. Mitigate by versioning the parser and logging a warning on unknown shapes.
- **A:** wrapping `createMessage` must never swallow or reorder stream chunks — a bug here breaks
  the agent loop, not just observability. Keep the wrapper a pure pass-through that only *observes*.
- **A:** OTel in the extension host adds startup cost and a network dependency; if MLflow is down,
  spans must fail open (drop, never block the request).
- **All:** secrets. Prompts may contain file contents / env. Decide whether to redact before
  shipping to a shared MLflow instance.
- **All:** `globalStoragePath` and the exact OTLP host/port must be confirmed on your machine
  before wiring anything.

---

## 6. Prioritized action plan

1. **Confirm the two unknowns** (5 min): (a) the real `globalStoragePath` on this box,
   (b) that `http://<mlflow-host>:5002/v1/traces` is reachable and accepts OTLP.
2. **Ship Strategy C** (30–60 min): Python watcher → MLflow runs. You see real data today, zero risk.
3. **Validate the data model** in the MLflow UI: is per-task granularity enough, or do you need
   per-request spans? (This decides whether A is worth it.)
4. **Build Strategy A** if per-request/real-time matters: OTel wrapper on `createMessage`,
   gated behind a setting, fail-open.
5. **Extend to the other call sites** (condense, enhance, embedders) only if step 3 shows gaps.
6. **Add redaction + a `ROO_MLFLOW_*` config surface** before anyone else uses the instance.

---

## 7. Open questions I need you to answer before I write code

1. **Real-time or post-hoc acceptable?** (real-time → A; post-hoc fine → C is enough)
2. **Per-request spans or per-task runs?** (spans → A; runs → C)
3. **Is it OK to modify + rebuild the Roo-Code source**, or must the released extension stay untouched?
4. **Which host/port** does the watcher/OTel exporter target — `localhost:5002` or `mlflow.infiscale.io`?
5. **Redaction:** log raw prompts (may contain file/env content) or hash/redact them?
