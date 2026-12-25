# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianChatMessageHistory — per-turn node_ids, chronological sort, archive clear."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from artesian_langchain.client import ArtesianClient, ArtesianError
from artesian_langchain.history import TURN_SCHEMA, ArtesianChatMessageHistory


def _make_turn_hit(
    msg_type: str,
    text: str,
    *,
    id: str,
    node_id: str,
    event_start: str,
    created_at: str,
    turn_index: int,
) -> dict:  # type: ignore[type-arg]
    envelope = {
        "schema": TURN_SCHEMA,
        "session_id": "sess-1",
        "turn_index": turn_index,
        "event_start": event_start,
        "created_at": created_at,
        "message": {
            "type": msg_type,
            "data": {"content": text, "additional_kwargs": {}, "type": msg_type},
        },
    }
    return {
        "score": 0.9,
        "id": id,
        "node_id": node_id,
        "content": json.dumps(envelope),
    }


_HUMAN_MSG_DICT = {
    "type": "human",
    "data": {"content": "Hello!", "additional_kwargs": {}, "type": "human"},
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
            project="demo",
            branch="main",
        )

    def test_messages_uses_filter_only_find_without_exact_node_id(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = []
        _ = history.messages
        call_args = mock_client.memory_find.call_args
        assert call_args[0][0] == ""
        assert "node_id" not in call_args[1]
        assert call_args[1]["session_id"] == "sess-1"
        assert call_args[1]["scope"] == "session"
        assert call_args[1]["agent_id"] == "test-agent"
        assert call_args[1]["project"] == "demo"

    def test_messages_sorted_chronologically_not_by_sha_id(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        # Deliberately invert SHA-style ids vs chronological order
        mock_client.memory_find.return_value = [
            _make_turn_hit(
                "ai",
                "third",
                id="0000-lowest-sha",
                node_id="chat-history/sess-1/turn-000002-ccc",
                event_start="2026-12-25T10:00:01Z",
                created_at="2026-12-25T10:00:02Z",
                turn_index=2,
            ),
            _make_turn_hit(
                "human",
                "first",
                id="ffff-highest-sha",
                node_id="chat-history/sess-1/turn-000000-aaa",
                event_start="2026-12-25T10:00:00Z",
                created_at="2026-12-25T10:00:00Z",
                turn_index=0,
            ),
            _make_turn_hit(
                "ai",
                "second",
                id="aaaa-middle-sha",
                node_id="chat-history/sess-1/turn-000001-bbb",
                event_start="2026-12-25T10:00:01Z",
                created_at="2026-12-25T10:00:02Z",
                turn_index=1,
            ),
        ]
        msgs = history.messages
        assert [m.content for m in msgs] == ["first", "second", "third"]

    def test_messages_skips_other_namespaces_and_malformed_records(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            {"score": 0.9, "id": "bad", "node_id": "chat-history/sess-1/turn-1", "content": "nope"},
            {
                "score": 0.9,
                "id": "other",
                "node_id": "other-ns/sess-1/turn-0",
                "content": json.dumps(_HUMAN_MSG_DICT),
            },
            {
                "score": 0.9,
                "id": "good",
                "node_id": "chat-history/sess-1/turn-000000-xyz",
                "content": json.dumps(_HUMAN_MSG_DICT),
            },
        ]
        msgs = history.messages
        assert len(msgs) == 1
        assert msgs[0].content == "Hello!"

    def test_add_messages_uses_unique_per_turn_node_ids(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.memory_store.return_value = {"id": "x", "node_id": "y"}
        history.add_messages([HumanMessage(content="Hi"), AIMessage(content="Hello")])

        assert mock_client.memory_store.call_count == 2
        c1 = mock_client.memory_store.call_args_list[0]
        c2 = mock_client.memory_store.call_args_list[1]
        assert c1[1]["node_id"].startswith("chat-history/sess-1/turn-000000-")
        assert c2[1]["node_id"].startswith("chat-history/sess-1/turn-000001-")
        assert c1[1]["node_id"] != c2[1]["node_id"]
        assert "event_start" in c1[1]
        assert c1[1]["project"] == "demo"
        assert "human" in c1[1]["tags"]
        assert "ai" in c2[1]["tags"]

        env1 = json.loads(c1[0][0])
        assert env1["schema"] == TURN_SCHEMA
        assert env1["turn_index"] == 0
        assert env1["message"]["type"] == "human"

    def test_clear_archives_governed_session(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.session_resume.return_value = {"revision": "rev-42"}
        mock_client.session_lifecycle.return_value = {"status": "archived"}

        history.clear()
        mock_client.session_resume.assert_called_once_with("sess-1", user_id=None, branch="main")
        mock_client.session_lifecycle.assert_called_once()
        lc_kwargs = mock_client.session_lifecycle.call_args[1]
        assert mock_client.session_lifecycle.call_args[0][0] == "archive"
        assert lc_kwargs["session_id"] == "sess-1"
        assert lc_kwargs["branch"] == "main"
        assert lc_kwargs["expected_revision"] == "rev-42"

    def test_clear_noop_when_no_session(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.session_resume.side_effect = ArtesianError("not found", returncode=1)
        history.clear()
        mock_client.session_lifecycle.assert_not_called()

    @patch("subprocess.run")
    def test_mocked_cli_clear_integration(self, mock_run: MagicMock) -> None:
        completed = MagicMock(spec=subprocess.CompletedProcess)
        completed.returncode = 0
        completed.stderr = ""
        completed.stdout = json.dumps({"revision": "rev-7"})
        mock_run.return_value = completed

        history = ArtesianChatMessageHistory("sess-9", client=ArtesianClient(), branch="main")
        history.clear()
        cmd = mock_run.call_args[0][0]
        assert cmd[:4] == ["artesian", "session", "lifecycle", "archive"]
        assert "--expected-revision" in cmd and "rev-7" in cmd

    @pytest.mark.asyncio
    async def test_async_delegates(
        self, history: ArtesianChatMessageHistory, mock_client: MagicMock
    ) -> None:
        mock_client.memory_store.return_value = {"id": "x", "node_id": "y"}
        mock_client.memory_find.return_value = []
        mock_client.session_resume.return_value = {"revision": "rev-1"}
        await history.aadd_messages([HumanMessage(content="async hi")])
        assert await history.aget_messages() == []
        await history.aclear()
        mock_client.memory_store.assert_called_once()
        mock_client.session_lifecycle.assert_called_once()
