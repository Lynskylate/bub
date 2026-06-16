"""Record builtin agent spans and project selected spans into tape entries."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from bub.builtin.store import ForkTapeStore
from bub.runtime import BubError
from bub.tape import TapeEntry

GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_AGENT_NAME = "gen_ai.agent.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_SYSTEM_INSTRUCTIONS = "gen_ai.system_instructions"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID = "gen_ai.tool.call.id"

BUB_TAPE_NAME = "bub.tape.name"
BUB_RUN_ID = "bub.run.id"
AGENT_NAME = "bub"

type TapeProjection = tuple[str, TapeEntry]


class TapeSpanExporter(SpanExporter):
    """Export selected Bub spans into the durable tape stream."""

    def __init__(self, store: ForkTapeStore) -> None:
        self._store = store
        self._projections: dict[int, TapeProjection] = {}

    def bind(self, span: Span, *, tape: str, name: str, attributes: dict[str, Any]) -> None:
        self._projections[span.get_span_context().span_id] = (
            tape,
            TapeEntry(id=0, name=name, attributes=dict(attributes)),
        )

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            projection = self._projections.pop(span.context.span_id, None)
            if projection is None:
                continue
            tape, entry = projection
            self._store.append_nowait(tape, entry)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self._projections.clear()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _is_scalar_attribute(value: object) -> bool:
    return isinstance(value, bool | str | bytes | int | float)


def _set_scalar_event_attributes(span: Span, attributes: dict[str, Any]) -> None:
    for key, value in attributes.items():
        if _is_scalar_attribute(value):
            span.set_attribute(f"bub.event.{key}", value)


class AgentTelemetry:
    """Create OTel spans; tape persistence is handled by the span exporter."""

    def __init__(self, store: ForkTapeStore) -> None:
        self._exporter = TapeSpanExporter(store)
        self._provider = TracerProvider()
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        self._tracer = self._provider.get_tracer("bub.agent")

    def record(self, tape: str, name: str, attributes: dict[str, Any] | None = None, **extra: Any) -> None:
        entry_attributes = {**dict(attributes or {}), **extra}
        with self._tracer.start_as_current_span(f"bub.event {name}") as span:
            self._exporter.bind(span, tape=tape, name=name, attributes=entry_attributes)
            span.set_attribute(GEN_AI_OPERATION_NAME, "bub.event")
            span.set_attribute(BUB_TAPE_NAME, tape)
            span.set_attribute("bub.event.name", name)
            _set_scalar_event_attributes(span, entry_attributes)
            if run_id := entry_attributes.get("run_id"):
                span.set_attribute(BUB_RUN_ID, str(run_id))

    @contextlib.contextmanager
    def agent_run(self, tape: str, *, model: str, session_id: str | None = None) -> Iterator[Span]:
        with agent_span(self._tracer, tape=tape, model=model, session_id=session_id) as span:
            yield span

    @contextlib.contextmanager
    def model_request(
        self,
        tape: str,
        *,
        run_id: str,
        model: str,
        system_prompt: str | None,
    ) -> Iterator[Span]:
        with chat_span(self._tracer, tape=tape, run_id=run_id, model=model, system_prompt=system_prompt) as span:
            yield span

    def finish_model_request(
        self,
        span: Span,
        *,
        response_model: str | None = None,
    ) -> None:
        if response_model:
            span.set_attribute(GEN_AI_RESPONSE_MODEL, response_model)

    @contextlib.contextmanager
    def tool_call(
        self,
        tape: str,
        *,
        run_id: str,
        tool_name: str,
        call_id: str | None = None,
    ) -> Iterator[Span]:
        with tool_span(self._tracer, tape=tape, run_id=run_id, tool_name=tool_name, call_id=call_id) as span:
            yield span

    def error(self, tape: str, error: BubError, **meta: Any) -> None:
        self.record(tape, "error", error.as_dict(), **meta)


@contextlib.contextmanager
def agent_span(tracer: Tracer, *, tape: str, model: str, session_id: str | None = None) -> Iterator[Span]:
    with tracer.start_as_current_span(f"invoke_agent {AGENT_NAME}") as span:
        span.set_attribute(GEN_AI_OPERATION_NAME, "invoke_agent")
        span.set_attribute(GEN_AI_AGENT_NAME, AGENT_NAME)
        span.set_attribute(GEN_AI_REQUEST_MODEL, model)
        span.set_attribute(BUB_TAPE_NAME, tape)
        if session_id:
            span.set_attribute("session.id", session_id)
        yield span


@contextlib.contextmanager
def chat_span(
    tracer: Tracer,
    *,
    tape: str,
    run_id: str,
    model: str,
    system_prompt: str | None,
) -> Iterator[Span]:
    with tracer.start_as_current_span(f"chat {model}") as span:
        span.set_attribute(GEN_AI_OPERATION_NAME, "chat")
        span.set_attribute(GEN_AI_REQUEST_MODEL, model)
        span.set_attribute(BUB_TAPE_NAME, tape)
        span.set_attribute(BUB_RUN_ID, run_id)
        if system_prompt:
            span.set_attribute(GEN_AI_SYSTEM_INSTRUCTIONS, system_prompt)
        yield span


@contextlib.contextmanager
def tool_span(
    tracer: Tracer,
    *,
    tape: str,
    run_id: str,
    tool_name: str,
    call_id: str | None,
) -> Iterator[Span]:
    with tracer.start_as_current_span(f"execute_tool {tool_name}") as span:
        span.set_attribute(GEN_AI_OPERATION_NAME, "execute_tool")
        span.set_attribute(GEN_AI_TOOL_NAME, tool_name)
        span.set_attribute(BUB_TAPE_NAME, tape)
        span.set_attribute(BUB_RUN_ID, run_id)
        if call_id:
            span.set_attribute(GEN_AI_TOOL_CALL_ID, call_id)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
