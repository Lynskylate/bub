from __future__ import annotations

import pytest

from bub.builtin.context import default_tape_context
from bub.builtin.store import ForkTapeStore
from bub.builtin.telemetry import AgentTelemetry
from bub.tape import InMemoryTapeStore, TapeEntry, build_messages


@pytest.mark.asyncio
async def test_agent_telemetry_exports_event_span_to_current_fork() -> None:
    parent = InMemoryTapeStore()
    store = ForkTapeStore(parent)
    telemetry = AgentTelemetry(store)

    async with store.fork("ops", merge_back=True):
        telemetry.record(
            "ops",
            "step",
            {
                "status": "ok",
                "calls": [{"id": "call-1", "function": {"name": "search", "arguments": "{}"}}],
            },
            run_id="run-1",
        )

    entries = parent.read("ops")
    assert entries is not None
    assert [(entry.name, entry.attributes) for entry in entries] == [
        (
            "step",
            {
                "status": "ok",
                "calls": [{"id": "call-1", "function": {"name": "search", "arguments": "{}"}}],
                "run_id": "run-1",
            },
        )
    ]


def test_default_context_projects_tool_events_to_messages() -> None:
    calls = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "search", "arguments": '{"query": "x"}'},
        }
    ]
    entries = [
        TapeEntry(id=0, name="message", attributes={"role": "user", "content": "find x"}),
        TapeEntry(id=0, name="tool_call", attributes={"calls": calls}),
        TapeEntry(id=0, name="tool_result", attributes={"results": [{"value": 1}]}),
    ]

    messages = build_messages(entries, default_tape_context())

    assert messages == [
        {"role": "user", "content": "find x"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "content": '{"value": 1}', "tool_call_id": "call-1", "name": "search"},
    ]


def test_default_context_projects_direct_tool_result_events() -> None:
    entries = [
        TapeEntry(
            id=0,
            name="tool_result",
            attributes={"result": "ok", "tool_call_id": "call-1", "name": "search"},
        )
    ]

    messages = build_messages(entries, default_tape_context())

    assert messages == [{"role": "tool", "content": "ok", "tool_call_id": "call-1", "name": "search"}]
