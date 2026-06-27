# SPDX-License-Identifier: Apache-2.0
"""ArtesianChatMessageHistory: LangChain BaseChatMessageHistory backed by Artesian.

Chat messages are stored as governed memory records in Artesian. This means:
  - Every message passes through Artesian's qualify-gate before being admitted
  - Recall uses Artesian's hybrid retrieval (not simple sequential replay)
  - Messages survive cross-agent session handoff via OCF

CLI commands used:
  - messages property  → `artesian memory find <session_id>` scoped to session
  - add_messages()     → `artesian memory store <content>` per message
  - clear()           → not directly supported; raises NotImplementedError
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

from artesian_langchain.client import ArtesianClient


class ArtesianChatMessageHistory(BaseChatMessageHistory):
    """LangChain chat message history scoped to an Artesian memory session.

    Messages are stored as Artesian memory records tagged by session_id and
    namespace, so they participate in Artesian's governance (qualify-gate,
    hybrid retrieval, TTL eviction) rather than living in an uncontrolled store.

    Args:
        session_id: Unique identifier for this conversation session.
        client: An ArtesianClient instance. Created with defaults if not provided.
        namespace: Artesian namespace (node_id prefix) for this history.
            Defaults to "chat-history".
        scope: Artesian memory scope. Defaults to "session".
        agent_id: Optional agent identifier for Artesian scoping.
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
        max_messages: int = 100,
    ) -> None:
        self._session_id = session_id
        self._client = client or ArtesianClient()
        self._namespace = namespace
        self._scope = scope
        self._agent_id = agent_id
        self._max_messages = max_messages

    @property
    def _node_id(self) -> str:
        """Compose the Artesian node_id from namespace + session_id."""
        return f"{self._namespace}/{self._session_id}"

    def _serialize_message(self, message: BaseMessage) -> str:
        """Serialize a single BaseMessage to a JSON string for Artesian storage."""
        return json.dumps(messages_to_dict([message])[0], ensure_ascii=False)

    def _deserialize_hits(self, hits: list[dict]) -> list[BaseMessage]:  # type: ignore[type-arg]
        """Convert Artesian find hits to BaseMessage instances.

        Hits may come back in score-ordered (not insertion-ordered) sequence.
        We re-sort by Artesian id (lexicographic proxy for insertion order)
        and then deserialize each JSON content blob.
        """
        # Sort by id so we get insertion order (Artesian ids are UUID-style)
        sorted_hits = sorted(hits, key=lambda h: h.get("id", ""))
        messages: list[BaseMessage] = []
        for hit in sorted_hits:
            content = hit.get("content", "")
            try:
                msg_dict = json.loads(content)
                parsed = messages_from_dict([msg_dict])
                messages.extend(parsed)
            except (json.JSONDecodeError, ValueError, KeyError):
                # Skip malformed records silently
                continue
        return messages

    # ------------------------------------------------------------------
    # Sync interface
    # ------------------------------------------------------------------

    @property
    def messages(self) -> list[BaseMessage]:  # type: ignore[override]
        """Retrieve all messages for this session via `artesian memory find`."""
        hits = self._client.memory_find(
            self._session_id,
            limit=self._max_messages,
            node_id=self._node_id,
            scope=self._scope,
            session_id=self._session_id,
            agent_id=self._agent_id,
        )
        return self._deserialize_hits(hits)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Store messages via `artesian memory store`, one record per message."""
        for message in messages:
            content = self._serialize_message(message)
            self._client.memory_store(
                content,
                node_id=self._node_id,
                tags=["chat-message", f"session:{self._session_id}", message.type],
                scope=self._scope,
                session_id=self._session_id,
                agent_id=self._agent_id,
            )

    def clear(self) -> None:
        """Clear is not directly supported by the Artesian CLI transport."""
        raise NotImplementedError(
            "ArtesianChatMessageHistory does not support clear() via the CLI transport. "
            "Use `artesian memory evict --session-id <id>` to archive messages."
        )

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
        """Async clear — not supported."""
        await asyncio.to_thread(self.clear)
