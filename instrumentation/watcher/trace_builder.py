"""Build an MLflow span tree from a Roo-Code task directory.

Pure module: no MLflow import. Input is parsed JSON, output is a plain
dict tree that trace_logger emits.
"""

import logging
from pathlib import Path

from .parsers import (
    parse_api_messages,
    parse_condense_events,
    parse_task_metadata,
    parse_ui_messages,
)

logger = logging.getLogger(__name__)

NS_PER_MS = 1_000_000
EPSILON_NS = 1_000_000  # 1ms minimum span duration
USAGE_TOLERANCE_MS = 1000  # 1s window for matching usage to its turn


def _ts_ns(ts_ms) -> int:
    try:
        return int(float(ts_ms)) * NS_PER_MS
    except (TypeError, ValueError):
        return 0


def _ts_ms_safe(ts_ms) -> int:
    """Guarded ms conversion: malformed/missing -> 0 (mirrors _ts_ns)."""
    try:
        return int(float(ts_ms))
    except (TypeError, ValueError):
        return 0


def _span(name, span_type, parent=None, inputs=None, outputs=None,
          attributes=None, metadata=None, start_ns=0, end_ns=0) -> dict:
    return {
        "name": name,
        "span_type": span_type,
        "parent": parent,
        "inputs": inputs,
        "outputs": outputs,
        "attributes": attributes,
        "metadata": metadata,
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
    }


def build_span_tree(task_dir: Path) -> dict | None:
    """Build the span tree for one task dir. Returns None if there is no
    parseable api_conversation_history.json."""
    metadata = parse_task_metadata(task_dir / "task_metadata.json")
    if metadata is None:
        return None
    api_msgs = parse_api_messages(task_dir / "api_conversation_history.json")
    if api_msgs is None:
        return None
    ui_msgs = parse_ui_messages(task_dir / "ui_messages.json") or []

    task_id = str(metadata.get("id", task_dir.name))
    session_id = str(metadata.get("rootTaskId") or task_id)
    model = str(metadata.get("apiConfigName", ""))

    warnings: list[str] = []
    skipped_blocks = 0

    usages = _parse_usage_safe(task_dir, ui_msgs, warnings)
    condenses = _parse_condense_safe(task_dir, ui_msgs, warnings)

    # --- root span ---
    first_ts = _ts_ns(api_msgs[0].get("ts")) if api_msgs else 0
    # Root end = max valid ts across ALL api messages (a malformed/missing ts
    # on the last message must not collapse the root's end).
    valid_ts = [t for t in (_ts_ns(m.get("ts")) for m in api_msgs) if t > 0]
    last_ts = max(valid_ts) if valid_ts else 0
    first_user = _first_user_text(api_msgs)
    last_assistant = _last_assistant_text(api_msgs)
    root = _span(
        f"roocode-task-{task_id}",
        "CHAIN",
        inputs={"messages": [{"role": "user", "content": first_user}]},
        outputs=(
            {"choices": [{"message": {"role": "assistant", "content": last_assistant}}]}
            if last_assistant else None
        ),
        metadata={
            "mlflow.trace.session": session_id,
            "mlflow.roocode.workspace": str(metadata.get("workspace", "")),
            "mlflow.roocode.mode": str(metadata.get("mode", "")),
            "mlflow.roocode.api_config_name": model,
        },
        start_ns=first_ts,
        end_ns=max(last_ts, first_ts + EPSILON_NS),
    )
    spans = [root]

    # --- LLM + TOOL spans, one LLM per assistant message ---
    assistant_msgs = [m for m in api_msgs if m.get("role") == "assistant"]
    unused_usage = set(range(len(usages)))
    for i, msg in enumerate(assistant_msgs):
        start_ns = _ts_ns(msg.get("ts"))
        next_ts = _ts_ns(assistant_msgs[i + 1].get("ts")) if i + 1 < len(assistant_msgs) else 0
        end_ns = next_ts if next_ts > start_ns else start_ns + EPSILON_NS

        text_parts = []
        tool_calls = []
        for block in msg.get("content") or []:
            if not isinstance(block, dict):
                skipped_blocks += 1
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(block)
            else:
                skipped_blocks += 1
                warnings.append(f"skipped unknown content block type {btype!r}")

        llm_inputs = {
            "messages": _conversation_up_to(api_msgs, msg),
            "model": model,
        }
        outputs = {}
        if text_parts:
            outputs["text"] = "\n".join(text_parts)
        if tool_calls:
            outputs["tool_calls"] = [
                {"id": b.get("id"), "name": b.get("name"), "input": b.get("input")}
                for b in tool_calls
            ]

        attributes = {"mlflow.llm.model": model}
        turn_ts = _ts_ms_safe(msg.get("ts", 0))
        matched_idx = None
        for j in sorted(unused_usage):
            if usages[j]["ts"] <= turn_ts + USAGE_TOLERANCE_MS:
                matched_idx = j
                break
        if matched_idx is not None:
            unused_usage.discard(matched_idx)
            u = usages[matched_idx]
            attributes["mlflow.chat.tokenUsage"] = {
                "input_tokens": int(u["tokens_in"]),
                "output_tokens": int(u["tokens_out"]),
                "total_tokens": int(u["tokens_in"] + u["tokens_out"]),
            }
            attributes["mlflow.llm.cost"] = u["cost"]
        else:
            warnings.append(
                f"no api_req_started usage for LLM turn {i + 1}; "
                "omitting token/cost attributes"
            )

        llm = _span(
            f"turn-{i + 1}",
            "LLM",
            parent=root,
            inputs=llm_inputs,
            outputs=outputs or None,
            attributes=attributes,
            start_ns=start_ns,
            end_ns=end_ns,
        )
        spans.append(llm)

        # TOOL children: match tool_use blocks to tool_result blocks
        for block in tool_calls:
            tool_name = str(block.get("name", "tool"))
            tool_input = block.get("input")
            result = _find_tool_result(api_msgs, block.get("id"))
            tool = _span(
                tool_name,
                "TOOL",
                parent=llm,
                inputs=tool_input,
                outputs={"result": result} if result is not None else None,
                start_ns=start_ns,
                end_ns=end_ns,
            )
            spans.append(tool)

    # --- condense spans (interleaved by ts, children of root) ---
    for c in condenses:
        c_start = _ts_ns(c["ts"])
        spans.append(_span(
            "condense_context",
            "CHAIN",
            parent=root,
            inputs={"new_context_tokens": c["new_context_tokens"]},
            attributes={"mlflow.llm.cost": c["cost"]},
            start_ns=c_start,
            end_ns=c_start + EPSILON_NS,
        ))

    # --- UI-side human-in-the-loop spans (children of root) ---
    for m in ui_msgs:
        mtype = m.get("type")
        label = m.get("say") or m.get("ask")
        if mtype not in ("say", "ask") or not label:
            continue
        if label in ("api_req_started", "condense_context"):
            continue  # already represented
        text = m.get("text")
        ui_span = _span(
            f"{mtype}:{label}",
            "CHAIN",
            parent=root,
            inputs={"text": text} if isinstance(text, str) else None,
            start_ns=_ts_ns(m.get("ts")),
            end_ns=_ts_ns(m.get("ts")) + EPSILON_NS,
        )
        spans.append(ui_span)

    last_api_ts = _ts_ms_safe(api_msgs[-1].get("ts", 0)) if api_msgs else 0
    last_ui_ts = _ts_ms_safe(ui_msgs[-1].get("ts", 0)) if ui_msgs else 0

    return {
        "task_id": task_id,
        "session_id": session_id,
        "root": root,
        "spans": spans,
        "warnings": warnings,
        "skipped_blocks": skipped_blocks,
        "api_msg_count": len(api_msgs),
        "last_api_ts": last_api_ts,
        "ui_msg_count": len(ui_msgs),
        "last_ui_ts": last_ui_ts,
    }


def _parse_usage_safe(task_dir: Path, ui_msgs: list[dict], warnings: list[str]) -> list[dict]:
    from .parsers import parse_api_req_usage
    try:
        return parse_api_req_usage(ui_msgs)
    except Exception as e:  # defensive: never crash the builder
        warnings.append(f"failed to parse api_req usage: {e}")
        return []


def _parse_condense_safe(task_dir: Path, ui_msgs: list[dict], warnings: list[str]) -> list[dict]:
    try:
        return parse_condense_events(ui_msgs)
    except Exception as e:
        warnings.append(f"failed to parse condense events: {e}")
        return []


def _first_user_text(api_msgs: list[dict]) -> str:
    for m in api_msgs:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and b.get("type") == "text":
                    return str(b.get("text", ""))
    return ""


def _last_assistant_text(api_msgs: list[dict]) -> str:
    for m in reversed(api_msgs):
        if m.get("role") != "assistant":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(b.get("text", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            if parts:
                return "\n".join(parts)
    return ""


def _conversation_up_to(api_msgs: list[dict], up_to_msg: dict) -> list[dict]:
    """The conversation as the LLM saw it: all messages up to and including
    the given assistant message, in OpenAI-ish message form."""
    out = []
    for m in api_msgs:
        role = m.get("role")
        content = m.get("content")
        if role == "user" and isinstance(content, str):
            out.append({"role": "user", "content": content})
        elif role == "user" and isinstance(content, list):
            texts = [
                str(b.get("content", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "tool_result"
            ]
            if texts:
                out.append({"role": "tool", "content": "\n".join(texts)})
        elif role == "assistant":
            texts = [
                str(b.get("text", ""))
                for b in (content if isinstance(content, list) else [])
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            tools = [
                {"id": b.get("id"), "name": b.get("name"), "input": b.get("input")}
                for b in (content if isinstance(content, list) else [])
                if isinstance(b, dict) and b.get("type") == "tool_use"
            ]
            entry = {"role": "assistant", "content": "\n".join(texts) or None}
            if tools:
                entry["tool_calls"] = tools
            out.append(entry)
        if m is up_to_msg:
            break
    return out


def _find_tool_result(api_msgs: list[dict], tool_use_id) -> str | None:
    if not tool_use_id:
        return None
    for m in api_msgs:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if (isinstance(b, dict) and b.get("type") == "tool_result"
                    and b.get("tool_use_id") == tool_use_id):
                c = b.get("content")
                if isinstance(c, str):
                    return c
                if isinstance(c, list):
                    parts = [
                        str(x.get("text", ""))
                        for x in c
                        if isinstance(x, dict) and x.get("type") == "text"
                    ]
                    return "\n".join(parts)
                return str(c)
    return None
