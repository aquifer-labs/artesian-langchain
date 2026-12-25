# SPDX-License-Identifier: Apache-2.0
"""ArtesianChatMessageHistory: LangChain BaseChatMessageHistory backed by Artesian.

Chat messages are stored as governed session-scoped memory records with unique
per-turn `node_id`s (`<namespace>/<session_id>/turn-<index>-<suffix>`) and real
RFC 3339 timestamps (`event_start`, `created_at`). Recall orders turns
chronologically by `(event_start, created_at, turn_index)` rather than by
content-hash/SHA-256 `id`, and `clear()` archives the active governed session
revision via `artesian session lifecycle archive`.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

from artesian_langchain.client import ArtesianClient, ArtesianError

TURN_SCHEMA = "artesian.langgraph.turn.v2"
_SORT_FALLBACK_DT = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc)


def _now_rfc3339() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_rfc3339(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


class ArtesianChatMessageHistory(BaseChatMessageHistory):
    """LangChain chat message history scoped to an Artesian memory session.

    Args:
        session_id: Unique identifier for this conversation session.
        client: An ArtesianClient instance. Created with defaults if not provided.
        namespace: Artesian namespace prefix for turn node_ids.
            Defaults to "chat-history".
        scope: Artesian memory scope. Defaults to "session".
        agent_id: Optional agent identifier for Artesian scoping.
        project: Optional Artesian project scope passed as --project.
        user_id: Optional user identifier for session archive.
        task_id: Optional task identifier for session archive.
        branch: Governed session branch name used for archive. Defaults to "main".
        max_messages: Maximum number of messages to retrieve. Defaults to 100.
    """

    def __init__(
        self,
        session_id: str,
        client: ArtesianClient | None = None,
        *,
        namespace: str = "chat-history",
        scope: str = "session",
        agent_id: str | None = None,
        project: str | None = None,
        user_id: str | None = None,
        task_id: str | None = None,
        branch: str = "main",
        max_messages: int = 100,
    ) -> None:
        self._session_id = session_id
        self._client = client or ArtesianClient()
        self._namespace = namespace
        self._scope = scope
        self._agent_id = agent_id
        self._project = project
        self._user_id = user_id
        self._task_id = task_id
        self._branch = branch
        self._max_messages = max_messages
        self._turn_counter = 0

    @property
    def _node_prefix(self) -> str:
        """Base node_id prefix for all turns in this session."""
        return f"{self._namespace}/{self._session_id}"

    def _next_turn_node_id(self, turn_index: int) -> str:
        """Generate a unique per-turn node_id to avoid CAS collisions."""
        suffix = uuid.uuid4().hex[:8]
        return f"{self._node_prefix}/turn-{turn_index:06d}-{suffix}"

    def _serialize_turn(
        self, message: BaseMessage, turn_index: int, timestamp: str
    ) -> str:
        """Serialize a message with chronological ordering metadata."""
        msg_dict = messages_to_dict([message])[0]
        envelope: dict[str, Any] = {
            "schema": TURN_SCHEMA,
            "session_id": self._session_id,
            "turn_index": turn_index,
            "event_start": timestamp,
            "created_at": timestamp,
            "message": msg_dict,
        }
        return json.dumps(envelope, ensure_ascii=False)

    def _parse_hit(
        self, hit: dict[str, Any], fallback_pos: int
    ) -> tuple[tuple[datetime, datetime, int], BaseMessage] | None:
        """Parse a single hit into ((event_start, created_at, turn_index), BaseMessage)."""
        node_id = str(hit.get("node_id", ""))
        if node_id and node_id != self._node_prefix and not node_id.startswith(
            f"{self._node_prefix}/"
        ):
            return None

        raw_content = str(hit.get("content", ""))
        try:
            payload = json.loads(raw_content)
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None

        raw_meta = hit.get("metadata")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        if payload.get("schema") == TURN_SCHEMA and isinstance(payload.get("message"), dict):
            msg_dict = payload["message"]
            raw_turn = payload.get("turn_index", fallback_pos)
            turn_index = raw_turn if isinstance(raw_turn, int) else fallback_pos
            event_start = (
                _parse_rfc3339(hit.get("event_start"))
                or _parse_rfc3339(meta.get("event_start"))
                or _parse_rfc3339(payload.get("event_start"))
            )
            created_at = (
                _parse_rfc3339(hit.get("created_at"))
                or _parse_rfc3339(meta.get("created_at"))
                or _parse_rfc3339(payload.get("created_at"))
            )
        else:
            msg_dict = payload
            raw_turn = hit.get("turn_index", meta.get("turn_index", fallback_pos))
            turn_index = raw_turn if isinstance(raw_turn, int) else fallback_pos
            event_start = _parse_rfc3339(hit.get("event_start")) or _parse_rfc3339(
                meta.get("event_start")
            )
            created_at = _parse_rfc3339(hit.get("created_at")) or _parse_rfc3339(
                meta.get("created_at")
            )

        sort_event_start = event_start or created_at or _SORT_FALLBACK_DT
        sort_created_at = created_at or event_start or _SORT_FALLBACK_DT

        try:
            parsed_msgs = messages_from_dict([msg_dict])
        except (ValueError, KeyError, TypeError):
            return None
        if not parsed_msgs:
            return None
        return (sort_event_start, sort_created_at, turn_index), parsed_msgs[0]

    def _deserialize_hits(self, hits: list[dict[str, Any]]) -> list[BaseMessage]:
        """Convert Artesian hits to BaseMessages sorted by (event_start, created_at, turn_index)."""
        parsed_entries: list[tuple[tuple[datetime, datetime, int], BaseMessage]] = []
        for pos, hit in enumerate(hits):
            entry = self._parse_hit(hit, fallback_pos=pos)
            if entry is not None:
                parsed_entries.append(entry)
        parsed_entries.sort(key=lambda item: item[0])
        return [msg for _, msg in parsed_entries]

    # ------------------------------------------------------------------
    # Sync interface
    # ------------------------------------------------------------------

    @property
    def messages(self) -> list[BaseMessage]:  # type: ignore[override]
        """Retrieve session messages sorted chronologically via `artesian memory find`."""
        kwargs: dict[str, Any] = {
            "limit": self._max_messages,
            "scope": self._scope,
            "session_id": self._session_id,
            "agent_id": self._agent_id,
        }
        if self._project is not None:
            kwargs["project"] = self._project
        hits = self._client.memory_find("", **kwargs)
        return self._deserialize_hits(hits)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Store messages with unique per-turn node_ids and RFC 3339 event_start."""
        for message in messages:
            turn_index = self._turn_counter
            self._turn_counter += 1
            now_iso = _now_rfc3339()
            node_id = self._next_turn_node_id(turn_index)
            content = self._serialize_turn(message, turn_index, now_iso)
            kwargs: dict[str, Any] = {
                "node_id": node_id,
                "tags": [
                    "chat-message",
                    f"session:{self._session_id}",
                    f"turn:{turn_index}",
                    message.type,
                ],
                "scope": self._scope,
                "session_id": self._session_id,
                "agent_id": self._agent_id,
                "event_start": now_iso,
            }
            if self._project is not None:
                kwargs["project"] = self._project
            self._client.memory_store(content, **kwargs)

    def clear(self) -> None:
        """Archive the active governed session revision via `session lifecycle archive`."""
        task_query = self._task_id or self._session_id
        try:
            packet = self._client.session_resume(
                task_query,
                user_id=self._user_id,
                branch=self._branch,
            )
        except ArtesianError:
            return

        revision = packet.get("revision")
        if not isinstance(revision, str) or not revision:
            return

        self._client.session_lifecycle(
            "archive",
            session_id=self._session_id,
            branch=self._branch,
            request_id=f"archive-{self._session_id}-{uuid.uuid4().hex[:8]}",
            expected_revision=revision,
            user_id=self._user_id,
            task_id=self._task_id,
        )
        self._turn_counter = 0

    # ------------------------------------------------------------------
    # Async interface
    # ------------------------------------------------------------------

    async def aget_messages(self) -> list[BaseMessage]:
        """Async version of messages property."""
        return await asyncio.to_thread(lambda: self.messages)

    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Async version of add_messages."""
        await asyncio.to_thread(self.add_messages, messages)

    async def aclear(self) -> None:
        """Async version of clear()."""
        await asyncio.to_thread(self.clear)
