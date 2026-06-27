# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianChatMessageHistory — command construction and message parsing.

The ArtesianClient is mocked so no live artesian binary or backend is needed.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from artesian_langchain.history import ArtesianChatMessageHistory


def _make_hit(content_obj: dict, id: str = "id1", node_id: str = "chat-history/sess-1") -> dict:  # type: ignore[type-arg]
    return {
        "score": 0.9,
        "id": id,
        "node_id": node_id,
        "content": json.dumps(content_obj),
    }


# Canonical LangChain serialized human message
_HUMAN_MSG_DICT = {
    "type": "human",
    "data": {"content": "Hello!", "additional_kwargs": {}, "type": "human"},
}

# Canonical LangChain serialized AI message
_AI_MSG_DICT = {
    "type": "ai",
    "data": {"content": "Hi there!", "additional_kwargs": {}, "type": "ai"},
}


class TestArtesianChatMessageHistory:
    @pytest.fixture()
    def mock_client(self) -> MagicMock:
        return MagicMock()

    @pytest.fixture()
    def history(self, mock_client: MagicMock) -> ArtesianChatMessageHistory:
        return ArtesianChatMessageHistory(
            "sess-1",
            client=mock_client,
            namespace="chat-history",
            scope="session",
            agent_id="test-agent",
        )

    def test_messages_calls_memory_find(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = []
        _ = history.messages
        mock_client.memory_find.assert_called_once()
        call_kwargs = mock_client.memory_find.call_args[1]
        assert call_kwargs["node_id"] == "chat-history/sess-1"
        assert call_kwargs["session_id"] == "sess-1"
        assert call_kwargs["scope"] == "session"
        assert call_kwargs["agent_id"] == "test-agent"

    def test_messages_returns_deserialized_messages(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            _make_hit(_HUMAN_MSG_DICT, id="id1"),
            _make_hit(_AI_MSG_DICT, id="id2"),
        ]
        msgs = history.messages
        assert len(msgs) == 2
        assert msgs[0].type == "human"
        assert msgs[0].content == "Hello!"
        assert msgs[1].type == "ai"
        assert msgs[1].content == "Hi there!"

    def test_messages_skips_malformed_records(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            {"score": 0.9, "id": "bad", "node_id": "chat-history/sess-1", "content": "not json"},
            _make_hit(_HUMAN_MSG_DICT, id="good"),
        ]
        msgs = history.messages
        # malformed skipped, only the valid one returned
        assert len(msgs) == 1
        assert msgs[0].content == "Hello!"

    def test_add_messages_calls_memory_store(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        from langchain_core.messages import AIMessage, HumanMessage

        mock_client.memory_store.return_value = {"id": "x", "node_id": "y"}
        history.add_messages([HumanMessage(content="Hi"), AIMessage(content="Hello")])

        assert mock_client.memory_store.call_count == 2
        first_call = mock_client.memory_store.call_args_list[0]
        content_str = first_call[0][0]
        parsed = json.loads(content_str)
        assert parsed["type"] == "human"

        first_kwargs = first_call[1]
        assert first_kwargs["node_id"] == "chat-history/sess-1"
        assert "chat-message" in first_kwargs["tags"]
        assert "session:sess-1" in first_kwargs["tags"]
        assert first_kwargs["scope"] == "session"

    def test_add_messages_tags_include_message_type(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        from langchain_core.messages import AIMessage

        mock_client.memory_store.return_value = {"id": "x", "node_id": "y"}
        history.add_messages([AIMessage(content="Hello")])
        tags = mock_client.memory_store.call_args[1]["tags"]
        assert "ai" in tags

    def test_clear_raises_not_implemented(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        with pytest.raises(NotImplementedError):
            history.clear()

    def test_messages_sorted_by_id(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        """Messages should come back in id-sorted order (insertion order proxy)."""
        mock_client.memory_find.return_value = [
            _make_hit(_AI_MSG_DICT, id="id2"),  # returned first by find (higher score)
            _make_hit(_HUMAN_MSG_DICT, id="id1"),  # lower score but earlier id
        ]
        msgs = history.messages
        assert msgs[0].type == "human"  # id1 sorts first
        assert msgs[1].type == "ai"  # id2 sorts second

    @pytest.mark.asyncio
    async def test_aadd_messages_delegates(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        from langchain_core.messages import HumanMessage

        mock_client.memory_store.return_value = {"id": "x", "node_id": "y"}
        await history.aadd_messages([HumanMessage(content="async hi")])
        mock_client.memory_store.assert_called_once()

    @pytest.mark.asyncio
    async def test_aget_messages_delegates(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = []
        msgs = await history.aget_messages()
        assert msgs == []
        mock_client.memory_find.assert_called_once()
