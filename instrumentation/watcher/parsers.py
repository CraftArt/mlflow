"""Parsers for Roo-Code task JSON files."""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

METADATA_FILE = "task_metadata.json"
API_HISTORY_FILE = "api_conversation_history.json"
UI_MESSAGES_FILE = "ui_messages.json"


def _safe_read_json(path: Path) -> Any | None:
    """Read and parse a JSON file, returning None on any failure."""
    try:
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to parse %s: %s", path, e)
        return None


def parse_task_metadata(path: Path) -> dict | None:
    """Parse task_metadata.json (HistoryItem schema)."""
    data = _safe_read_json(path)
    if isinstance(data, dict) and "id" in data:
        return data
    return None


def parse_api_messages(path: Path) -> list[dict] | None:
    """Parse api_conversation_history.json (ApiMessage array)."""
    data = _safe_read_json(path)
    if isinstance(data, list):
        return data
    return None


def parse_ui_messages(path: Path) -> list[dict] | None:
    """Parse ui_messages.json (ClineMessage array)."""
    data = _safe_read_json(path)
    if isinstance(data, list):
        return data
    return None


def extract_run_data(task_dir: Path) -> dict | None:
    """
    Combine all three task files into a single run-data dict.

    Returns None if task_metadata.json is missing or unparseable.
    """
    metadata = parse_task_metadata(task_dir / METADATA_FILE)
    if metadata is None:
        return None

    task_id = metadata.get("id", task_dir.name)

    params: dict[str, str] = {
        "task_id": task_id,
        "task_description": metadata.get("task", ""),
        "mode": metadata.get("mode", "unknown"),
        "workspace": metadata.get("workspace", ""),
        "api_config_name": metadata.get("apiConfigName", ""),
        "status": metadata.get("status", "unknown"),
    }

    try:
        metrics: dict[str, float] = {
            "tokens_in": float(metadata.get("tokensIn", 0)),
            "tokens_out": float(metadata.get("tokensOut", 0)),
            "cache_writes": float(metadata.get("cacheWrites", 0)),
            "cache_reads": float(metadata.get("cacheReads", 0)),
            "total_cost": float(metadata.get("totalCost", 0)),
        }
    except (ValueError, TypeError) as e:
        logger.warning(
            "Non-numeric metric value in task %s metadata (%s); skipping task",
            task_id,
            e,
        )
        return None

    # Count API messages and UI messages as additional metrics
    api_msgs = parse_api_messages(task_dir / API_HISTORY_FILE)
    ui_msgs = parse_ui_messages(task_dir / UI_MESSAGES_FILE)
    if api_msgs is not None:
        metrics["api_message_count"] = float(len(api_msgs))
    if ui_msgs is not None:
        metrics["ui_message_count"] = float(len(ui_msgs))

    # Collect artifact file paths that exist
    artifacts: list[str] = []
    for filename in (METADATA_FILE, API_HISTORY_FILE, UI_MESSAGES_FILE):
        if (task_dir / filename).exists():
            artifacts.append(filename)

    return {
        "task_id": task_id,
        "params": params,
        "metrics": metrics,
        "artifacts": artifacts,
        "task_dir": task_dir,
    }


def parse_api_req_usage(ui_messages: list[dict]) -> list[dict]:
    """Extract per-turn token/cost from api_req_started say messages.

    Each api_req_started message's `text` field is JSON with real
    tokensIn/tokensOut/cost (see Roo-Code consolidateTokenUsage.ts).
    Returns one entry per such message, in file order. Unparseable text
    is skipped.
    """
    out: list[dict] = []
    for idx, msg in enumerate(ui_messages):
        try:
            if msg.get("type") != "say" or msg.get("say") != "api_req_started":
                continue
            text = msg.get("text")
            if not isinstance(text, str):
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            out.append({
                "tokens_in": float(parsed.get("tokensIn", 0) or 0),
                "tokens_out": float(parsed.get("tokensOut", 0) or 0),
                "cost": float(parsed.get("cost", 0) or 0),
                "ts": int(msg.get("ts", 0) or 0),
            })
        except (ValueError, TypeError, AttributeError) as e:
            logger.warning(
                "Skipping malformed api_req_started message at index %d: %s",
                idx,
                e,
            )
            continue
    return out


def parse_condense_events(ui_messages: list[dict]) -> list[dict]:
    """Extract context-condensation events with their real cost.

    condense_context say messages carry contextCondense: {newContextTokens, cost}.
    """
    out: list[dict] = []
    for idx, msg in enumerate(ui_messages):
        try:
            if msg.get("type") != "say" or msg.get("say") != "condense_context":
                continue
            cc = msg.get("contextCondense")
            if cc is None:
                cc = {}
            elif not isinstance(cc, dict):
                raise TypeError(
                    f"contextCondense is {type(cc).__name__}, expected dict"
                )
            out.append({
                "cost": float(cc.get("cost", 0) or 0),
                "new_context_tokens": int(cc.get("newContextTokens", 0) or 0),
                "ts": int(msg.get("ts", 0) or 0),
            })
        except (ValueError, TypeError, AttributeError) as e:
            logger.warning(
                "Skipping malformed condense_context message at index %d: %s",
                idx,
                e,
            )
            continue
    return out
