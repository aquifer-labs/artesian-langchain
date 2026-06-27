# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianSaver — command construction and checkpoint tuple mapping.

The ArtesianClient is mocked so no live artesian binary or backend is needed.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from artesian_langchain.checkpoint import ArtesianSaver


def _make_config(thread_id: str, checkpoint_id: str | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = {"thread_id": thread_id}
    if checkpoint_id:
        cfg["checkpoint_id"] = checkpoint_id
    return {"configurable": cfg}


def _make_checkpoint(checkpoint_id: str = "cp-1") -> dict[str, Any]:
    return {
        "v": 1,
        "id": checkpoint_id,
        "ts": "2026-01-01T00:00:00+00:00",
        "channel_values": {"key": "val"},
        "channel_versions": {},
        "versions_seen": {},
        "updated_channels": None,
    }


class TestArtesianSaver:
    @pytest.fixture()
    def mock_client(self) -> MagicMock:
        return MagicMock()

    @pytest.fixture()
    def saver(self, mock_client: MagicMock) -> ArtesianSaver:
        return ArtesianSaver(client=mock_client, agent_id_prefix="test-lg")

    def test_put_calls_session_checkpoint(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        summary = {
            "key": {"user_id": "", "session_id": "cp-1", "task_id": "thread-42"},
            "updated_at": "2026-01-01T00:00:00Z",
            "handed_off_from": None,
            "entry_count": 1,
            "token_count": None,
        }
        mock_client.session_checkpoint.return_value = summary

        config = _make_config("thread-42")
        checkpoint = _make_checkpoint("cp-1")
        meta = {
            "source": "input",
            "step": 0,
            "parents": {},
            "run_id": "",
            "counters_since_delta_snapshot": {},
        }
        new_config = saver.put(config, checkpoint, meta, {})

        mock_client.session_checkpoint.assert_called_once()
        call_kwargs = mock_client.session_checkpoint.call_args[1]
        assert call_kwargs["agent_id"] == "test-lg:thread-42"
        assert call_kwargs["task_id"] == "cp-1"
        # current_task encodes the checkpoint blob
        assert "checkpoint:cp-1" in call_kwargs["current_task"]
        assert "payload" in call_kwargs["current_task"]

        assert new_config["configurable"]["thread_id"] == "thread-42"
        assert new_config["configurable"]["checkpoint_id"] == "cp-1"

    def test_put_writes_calls_memory_store(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        mock_client.memory_store.return_value = {"id": "x", "node_id": "y"}
        config = _make_config("thread-42", "cp-1")
        saver.put_writes(config, [("channel_a", {"data": 1}), ("channel_b", "text")], "task-0")

        assert mock_client.memory_store.call_count == 2
        first_call = mock_client.memory_store.call_args_list[0]
        content = first_call[0][0]
        assert "write:channel=channel_a" in content
        tags = first_call[1]["tags"]
        assert "langgraph-write" in tags
        assert "thread:thread-42" in tags

    def test_get_tuple_returns_checkpoint_tuple(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        # Build a packet that embeds a serializable checkpoint
        checkpoint = _make_checkpoint("cp-9")
        metadata = {
            "source": "input",
            "step": 0,
            "parents": {},
            "run_id": "",
            "counters_since_delta_snapshot": {},
        }
        type_str, payload_bytes = saver.serde.dumps_typed((checkpoint, metadata))
        payload_hex = payload_bytes.hex()
        encoded = f"checkpoint:cp-9:type:{type_str}:payload:{payload_hex}"

        packet: dict[str, Any] = {
            "session": {"session_id": "cp-9", "task_id": "thread-1", "user_id": ""},
            "restored_working_state": encoded,
            "goal": None,
            "invariants": [],
            "sources": [],
            "schema": [],
            "snapshot": {"schema": [], "budget_tokens": 4096, "token_count": 0, "entries": []},
        }
        mock_client.session_resume.return_value = packet

        config = _make_config("thread-1")
        result = saver.get_tuple(config)

        mock_client.session_resume.assert_called_once_with("thread-1", user_id=None)
        assert result is not None
        assert result.config["configurable"]["thread_id"] == "thread-1"
        # The decoded checkpoint should have the original channel values
        assert result.checkpoint.get("channel_values") == {"key": "val"}

    def test_get_tuple_returns_none_when_no_session(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        from artesian_langchain.client import ArtesianError

        mock_client.session_resume.side_effect = ArtesianError("not found", returncode=1)
        result = saver.get_tuple(_make_config("thread-999"))
        assert result is None

    def test_list_yields_checkpoint_tuples(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        sessions = [
            {
                "key": {"user_id": "u", "session_id": "s1", "task_id": "t1"},
                "updated_at": "2026-01-01T00:00:00Z",
                "handed_off_from": None,
                "entry_count": 1,
                "token_count": None,
            },
            {
                "key": {"user_id": "u", "session_id": "s2", "task_id": "t2"},
                "updated_at": "2026-01-02T00:00:00Z",
                "handed_off_from": None,
                "entry_count": 2,
                "token_count": 500,
            },
        ]
        mock_client.session_list.return_value = sessions

        config = _make_config("t1")
        results = list(saver.list(config))

        mock_client.session_list.assert_called_once_with(task_id="t1")
        assert len(results) == 2
        assert results[0].config["configurable"]["thread_id"] == "t1"

    @pytest.mark.asyncio
    async def test_aput_delegates(self, saver: ArtesianSaver, mock_client: MagicMock) -> None:
        summary = {
            "key": {"user_id": "", "session_id": "cp-1", "task_id": "t1"},
            "updated_at": "2026-01-01T00:00:00Z",
            "handed_off_from": None,
            "entry_count": 1,
            "token_count": None,
        }
        mock_client.session_checkpoint.return_value = summary
        config = _make_config("t1")
        checkpoint = _make_checkpoint("cp-1")
        meta = {
            "source": "input",
            "step": 0,
            "parents": {},
            "run_id": "",
            "counters_since_delta_snapshot": {},
        }
        await saver.aput(config, checkpoint, meta, {})
        mock_client.session_checkpoint.assert_called_once()
