"""Tape context helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from bub.tape import TapeContext, TapeEntry


def default_tape_context() -> TapeContext:
    """Return the default context selection for Bub."""

    return TapeContext(select=_select_messages)


def _select_messages(entries: Iterable[TapeEntry], _context: TapeContext) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    pending_calls: list[dict[str, Any]] = []
    selected_entries = _entries_after_last_anchor(list(entries))

    for entry in selected_entries:
        match entry.name:
            case "anchor":
                _append_anchor_entry(messages, entry)
            case "message":
                _append_message_entry(messages, entry)
            case "tool_call":
                pending_calls = _append_tool_call_entry(messages, entry)
            case "tool_result":
                _append_tool_result_entry(messages, pending_calls, entry)
                pending_calls = []
    return messages


def _entries_after_last_anchor(entries: list[TapeEntry]) -> list[TapeEntry]:
    for index in range(len(entries) - 1, -1, -1):
        entry = entries[index]
        if entry.name == "anchor":
            return entries[index + 1 :]
    return entries


def _append_anchor_entry(messages: list[dict[str, Any]], entry: TapeEntry) -> None:
    content = f"[Anchor created: {entry.attributes.get('name')}]: {json.dumps(entry.attributes.get('state'), ensure_ascii=False)}"
    messages.append({"role": "assistant", "content": content})


def _append_message_entry(messages: list[dict[str, Any]], entry: TapeEntry) -> None:
    messages.append(dict(entry.attributes))


def _append_tool_call_entry(messages: list[dict[str, Any]], entry: TapeEntry) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = entry.attributes["calls"]
    if calls:
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
    return calls


def _append_tool_result_entry(
    messages: list[dict[str, Any]],
    pending_calls: list[dict[str, Any]],
    entry: TapeEntry,
) -> None:
    data = entry.attributes
    if "result" in data:
        messages.append(_build_direct_tool_result_message(data))
        return
    for index, result in enumerate(data["results"]):
        messages.append(_build_tool_result_message(result, pending_calls, index))


def _build_direct_tool_result_message(data: dict[str, Any]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "tool", "content": _render_tool_result(data.get("result"))}
    call_id = data.get("tool_call_id")
    if call_id:
        message["tool_call_id"] = call_id
    name = data.get("name")
    if name:
        message["name"] = name
    return message


def _build_tool_result_message(
    result: object,
    pending_calls: list[dict[str, Any]],
    index: int,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "tool", "content": _render_tool_result(result)}
    if index >= len(pending_calls):
        return message

    call = pending_calls[index]
    call_id = call.get("id")
    if call_id:
        message["tool_call_id"] = call_id

    name = call["function"]["name"]
    if name:
        message["name"] = name
    return message


def _render_tool_result(result: object) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False)
    except TypeError:
        return str(result)
