# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianSaver — governed session JSON payload checkpointing."""

from __future__ import annotations

import json
import subprocess
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from artesian_langchain.checkpoint import CHECKPOINT_SCHEMA, WRITE_SCHEMA, ArtesianSaver
from artesian_langchain.client import ArtesianClient, ArtesianError


def _make_config(thread_id: str, checkpoint_id: str | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = {"thread_id": thread_id}
    if checkpoint_id:
        cfg["checkpoint_id"] = checkpoint_id
    return {"configurable": cfg}


def _make_checkpoint(checkpoint_id: str = "cp-1") -> dict[str, Any]:
    return {
        "v": 1,
        "id": checkpoint_id,
        "ts": "2026-12-25T10:00:00Z",
        "channel_values": {"key": "val"},
        "channel_versions": {},
        "versions_seen": {},
        "updated_channels": None,
    }


def _make_metadata() -> dict[str, Any]:
    return {
        "source": "input",
        "step": 0,
        "parents": {},
        "run_id": "",
        "counters_since_delta_snapshot": {},
    }


class TestArtesianSaver:
    @pytest.fixture()
    def mock_client(self) -> MagicMock:
        return MagicMock()

    @pytest.fixture()
    def saver(self, mock_client: MagicMock) -> ArtesianSaver:
        return ArtesianSaver(
            client=mock_client,
            agent_id_prefix="test-lg",
            branch="review",
            project="demo",
        )

    def test_put_writes_governed_json_payload_without_hex(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        mock_client.session_checkpoint.return_value = {
            "status": "admitted",
            "revision": "rev-1",
            "packet": {"session": {"session_id": "thread-42", "task_id": "cp-1"}},
        }

        new_config = saver.put(
            _make_config("thread-42"),
            _make_checkpoint("cp-1"),
            _make_metadata(),
            {},
        )
        kwargs = mock_client.session_checkpoint.call_args[1]
        assert kwargs["agent_id"] == "test-lg:thread-42"
        assert kwargs["session_id"] == "thread-42"
        assert kwargs["task_id"] == "cp-1"
        assert kwargs["branch"] == "review"
        assert kwargs["request_id"] == "lg-cp-thread-42-cp-1"
        assert kwargs["entry_id"] == "cp-1"
        assert kwargs["project"] == "demo"
        assert kwargs["expected_revision"] is None
        assert "payload:" not in kwargs["current_task"]

        payload = json.loads(kwargs["entry_content"])
        assert payload["schema"] == CHECKPOINT_SCHEMA
        assert payload["checkpoint_id"] == "cp-1"
        assert payload["checkpoint"]["channel_values"] == {"key": "val"}

        assert new_config["configurable"]["thread_id"] == "thread-42"
        assert new_config["configurable"]["checkpoint_id"] == "cp-1"

        # Second checkpoint chains expected_revision cleanly
        mock_client.session_checkpoint.return_value = {"status": "admitted", "revision": "rev-2"}
        saver.put(_make_config("thread-42"), _make_checkpoint("cp-2"), _make_metadata(), {})
        assert mock_client.session_checkpoint.call_args[1]["expected_revision"] == "rev-1"

    def test_put_writes_stores_json_with_unique_node_ids(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        mock_client.memory_store.return_value = {"id": "x", "node_id": "y"}
        saver.put_writes(
            _make_config("thread-42", "cp-1"),
            [("channel_a", {"data": 1}), ("channel_b", "text")],
            "task-0",
        )
        assert mock_client.memory_store.call_count == 2
        first_call = mock_client.memory_store.call_args_list[0]
        second_call = mock_client.memory_store.call_args_list[1]
        rec1 = json.loads(first_call[0][0])
        assert rec1["schema"] == WRITE_SCHEMA
        assert rec1["channel"] == "channel_a"
        assert rec1["value"] == {"data": 1}
        assert first_call[1]["node_id"] != second_call[1]["node_id"]
        assert "event_start" in first_call[1]
        assert first_call[1]["project"] == "demo"

    def test_get_tuple_decodes_governed_snapshot_entry(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        encoded = saver._encode_checkpoint_envelope(
            "thread-1", "cp-9", _make_checkpoint("cp-9"), _make_metadata()
        )
        mock_client.session_resume.return_value = {
            "revision": "rev-9",
            "packet": {
                "session": {"session_id": "thread-1", "task_id": "thread-1", "user_id": ""},
                "snapshot": {"entries": [{"id": "cp-9", "content": encoded}]},
            },
        }
        result = saver.get_tuple(_make_config("thread-1"))
        mock_client.session_resume.assert_called_once_with(
            "thread-1", user_id=None, branch="review"
        )
        assert result is not None
        assert result.config["configurable"]["thread_id"] == "thread-1"
        assert result.config["configurable"]["checkpoint_id"] == "cp-9"
        assert result.checkpoint["channel_values"] == {"key": "val"}

    def test_get_tuple_decodes_non_json_serde_envelope(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        checkpoint = _make_checkpoint("cp-bin")
        checkpoint["channel_values"] = {"raw": b"abc"}
        encoded = saver._encode_checkpoint_envelope(
            "thread-b", "cp-bin", checkpoint, _make_metadata()
        )
        mock_client.session_resume.return_value = {
            "session": {"session_id": "thread-b", "task_id": "thread-b"},
            "entry_content": encoded,
        }
        result = saver.get_tuple(_make_config("thread-b"))
        assert result is not None
        assert result.checkpoint["channel_values"] == {"raw": b"abc"}

    def test_get_tuple_returns_none_when_no_session(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        mock_client.session_resume.side_effect = ArtesianError("not found", returncode=1)
        assert saver.get_tuple(_make_config("thread-999")) is None

    def test_list_yields_checkpoint_tuples_with_real_ts_and_limit(
        self, saver: ArtesianSaver, mock_client: MagicMock
    ) -> None:
        mock_client.session_list.return_value = [
            {"key": {"user_id": "u", "session_id": "s1", "task_id": "t1"}},
            {"key": {"user_id": "u", "session_id": "s2", "task_id": "t2"}},
        ]
        results = list(saver.list(_make_config("t1"), limit=1))
        assert len(results) == 1
        assert results[0].config["configurable"]["thread_id"] == "t1"
        assert not results[0].checkpoint["ts"].startswith("1970-")

    @patch("subprocess.run")
    def test_mocked_cli_roundtrip_integration(self, mock_run: MagicMock) -> None:
        completed = MagicMock(spec=subprocess.CompletedProcess)
        completed.returncode = 0
        completed.stderr = ""
        completed.stdout = json.dumps({"status": "admitted", "revision": "rev-1"})
        mock_run.return_value = completed

        saver = ArtesianSaver(client=ArtesianClient(project="proj"), branch="main")
        saver.put(_make_config("th-1"), _make_checkpoint("cp-1"), _make_metadata(), {})
        cp_cmd = mock_run.call_args[0][0]
        assert cp_cmd[:3] == ["artesian", "session", "checkpoint"]
        entry_json = cp_cmd[cp_cmd.index("--entry-content") + 1]
        assert json.loads(entry_json)["schema"] == CHECKPOINT_SCHEMA

        completed.stdout = json.dumps(
            {
                "revision": "rev-1",
                "session": {"session_id": "th-1", "task_id": "th-1"},
                "restored_working_state": entry_json,
            }
        )
        tup = saver.get_tuple(_make_config("th-1"))
        res_cmd = mock_run.call_args[0][0]
        assert res_cmd[:4] == ["artesian", "session", "resume", "th-1"]
        assert "--branch" in res_cmd and "main" in res_cmd
        assert tup is not None
        assert tup.checkpoint["channel_values"] == {"key": "val"}

    @pytest.mark.asyncio
    async def test_aput_delegates(self, saver: ArtesianSaver, mock_client: MagicMock) -> None:
        mock_client.session_checkpoint.return_value = {"status": "admitted", "revision": "rev-1"}
        await saver.aput(_make_config("t1"), _make_checkpoint("cp-1"), _make_metadata(), {})
        mock_client.session_checkpoint.assert_called_once()
