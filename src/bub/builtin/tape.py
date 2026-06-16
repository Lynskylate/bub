import contextlib
import hashlib
import inspect
import json
from collections.abc import AsyncGenerator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bub.builtin.store import ForkTapeStore
from bub.tape import AsyncTapeStore, Tape, TapeContext, TapeEntry, TapeQuery, build_messages


@dataclass(frozen=True)
class TapeInfo:
    """Runtime tape info summary."""

    name: str
    entries: int
    anchors: int
    last_anchor: str | None
    entries_since_last_anchor: int
    last_token_usage: int | None


@dataclass(frozen=True)
class AnchorSummary:
    """Rendered anchor summary."""

    name: str
    state: dict[str, object]


class TapeService:
    def __init__(self, archive_path: Path, store: ForkTapeStore, context: TapeContext | None = None) -> None:
        self._archive_path = archive_path
        self._store = store
        self._context = context or TapeContext()

    def query(self, tape_name: str) -> TapeQuery[AsyncTapeStore]:
        return TapeQuery(tape=tape_name, store=self._store)

    async def info(self, tape_name: str) -> TapeInfo:
        entries = list(await self._store.fetch_all(self.query(tape_name)))
        anchors = [(i, entry) for i, entry in enumerate(entries) if entry.name == "anchor"]
        if anchors:
            last_anchor = anchors[-1][1].attributes.get("name")
            entries_since_last_anchor = len(entries) - anchors[-1][0] - 1
        else:
            last_anchor = None
            entries_since_last_anchor = len(entries)
        return TapeInfo(
            name=tape_name,
            entries=len(entries),
            anchors=len(anchors),
            last_anchor=str(last_anchor) if last_anchor else None,
            entries_since_last_anchor=entries_since_last_anchor,
            last_token_usage=_last_token_usage(entries),
        )

    async def ensure_bootstrap_anchor(self, tape_name: str) -> None:
        anchors = list(await self._store.fetch_all(self.query(tape_name).names("anchor")))
        if not anchors:
            await self.handoff(tape_name, name="session/start", state={"owner": "human"})

    async def anchors(self, tape_name: str, limit: int = 20) -> list[AnchorSummary]:
        entries = list(await self._store.fetch_all(self.query(tape_name).names("anchor")))
        results: list[AnchorSummary] = []
        for entry in entries[-limit:]:
            name = str(entry.attributes.get("name", "-"))
            results.append(AnchorSummary(name=name, state=dict(entry.attributes["state"])))
        return results

    async def search(self, query: TapeQuery[AsyncTapeStore]) -> list[TapeEntry]:
        return list(await self._store.fetch_all(query))

    async def read_messages(self, tape: Tape) -> list[dict[str, Any]]:
        query = tape.context.build_query(self.query(tape.name))
        entries = await self._store.fetch_all(query)
        messages = build_messages(entries, tape.context)
        if inspect.isawaitable(messages):
            messages = await messages
        return messages

    async def handoff(
        self,
        tape_name: str,
        *,
        name: str,
        state: dict[str, Any] | None = None,
        **meta: Any,
    ) -> list[TapeEntry]:
        attributes = {"name": name, "state": state or {}, **meta}
        anchor = TapeEntry(id=0, name="anchor", attributes=attributes)
        handoff = TapeEntry(id=0, name="handoff", attributes=attributes)
        await self._store.append(tape_name, anchor)
        await self._store.append(tape_name, handoff)
        return [anchor, handoff]

    async def _archive(self, tape_name: str) -> Path:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self._archive_path.mkdir(parents=True, exist_ok=True)
        archive_path = self._archive_path / f"{tape_name}.jsonl.{stamp}.bak"
        with archive_path.open("w", encoding="utf-8") as f:
            for entry in await self._store.fetch_all(self.query(tape_name)):
                f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        return archive_path

    async def reset(self, tape_name: str, *, archive: bool = False) -> str:
        archive_path: Path | None = None
        if archive:
            archive_path = await self._archive(tape_name)
        await self._store.reset(tape_name)
        state = {"owner": "human"}
        if archive_path is not None:
            state["archived"] = str(archive_path)
        await self.handoff(tape_name, name="session/start", state=state)
        return f"Archived: {archive_path}" if archive_path else "ok"

    def session_tape(self, session_id: str, workspace: Path) -> Tape:
        workspace_hash = hashlib.md5(str(workspace.resolve()).encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        tape_name = (
            workspace_hash + "__" + hashlib.md5(session_id.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        )
        return Tape(name=tape_name, context=self._context)

    @contextlib.asynccontextmanager
    async def fork_tape(self, tape_name: str, merge_back: bool = True) -> AsyncGenerator[None, None]:
        async with self._store.fork(tape_name, merge_back=merge_back):
            yield


def _last_token_usage(entries: list[TapeEntry]) -> int | None:
    for entry in reversed(entries):
        if entry.name == "run" and (usage := entry.attributes.get("usage")):
            token_usage: dict[str, int] = usage
            return token_usage["total_tokens"]
    return None
