# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianClient — subprocess construction and response parsing.

All tests mock subprocess.run so no live artesian binary or backend is needed.
Tests assert BOTH command construction (argv) AND response parsing.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from artesian_langchain.client import (
    ArtesianClient,
    ArtesianError,
    _parse_find_output,
    _parse_store_output,
)


def _make_completed(stdout: str, returncode: int = 0) -> MagicMock:
    """Build a fake subprocess.CompletedProcess."""
    mock = MagicMock(spec=subprocess.CompletedProcess)
    mock.stdout = stdout
    mock.stderr = ""
    mock.returncode = returncode
    return mock


class TestParseHelpers:
    """Unit-test the plain-text parsers in isolation (no subprocess)."""

    def test_parse_find_output_basic(self) -> None:
        raw = "0.9123\tabc-id\tmy/node\tSome content here"
        hits = _parse_find_output(raw)
        assert len(hits) == 1
        assert hits[0]["score"] == pytest.approx(0.9123, abs=1e-4)
        assert hits[0]["id"] == "abc-id"
        assert hits[0]["node_id"] == "my/node"
        assert hits[0]["content"] == "Some content here"
        assert "source" not in hits[0]

    def test_parse_find_output_with_source_and_confidence(self) -> None:
        raw = "0.8000\tid2\tns\tContent\tsource=file.md\tconfidence=0.95"
        hits = _parse_find_output(raw)
        assert len(hits) == 1
        assert hits[0]["source"] == "file.md"
        assert hits[0]["confidence"] == pytest.approx(0.95, abs=1e-4)

    def test_parse_find_output_multiple_lines(self) -> None:
        raw = (
            "0.9\tid1\tns1\tFirst\n"
            "0.7\tid2\tns2\tSecond\n"
            "\n"  # blank line ignored
            "0.5\tid3\tns3\tThird"
        )
        hits = _parse_find_output(raw)
        assert len(hits) == 3

    def test_parse_find_output_malformed_line_skipped(self) -> None:
        raw = "bad-line\n0.9\tid1\tns1\tGood"
        hits = _parse_find_output(raw)
        assert len(hits) == 1
        assert hits[0]["id"] == "id1"

    def test_parse_store_output(self) -> None:
        raw = "stored memory id=abc-123 node_id=my/node"
        result = _parse_store_output(raw)
        assert result["id"] == "abc-123"
        assert result["node_id"] == "my/node"

    def test_parse_store_output_empty(self) -> None:
        result = _parse_store_output("something unexpected")
        assert result["id"] == ""
        assert result["node_id"] == ""


class TestClientCommandConstruction:
    """Tests that ArtesianClient builds the correct argv for each command."""

    @patch("subprocess.run")
    def test_memory_find_basic_argv(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("0.9\tid\tnode\tcontent")
        client = ArtesianClient()
        client.memory_find("my query")

        called_cmd = mock_run.call_args[0][0]
        assert called_cmd[0] == "artesian"
        assert "memory" in called_cmd
        assert "find" in called_cmd
        assert "my query" in called_cmd
        assert "--limit" in called_cmd
        assert "10" in called_cmd

    @patch("subprocess.run")
    def test_memory_find_with_scope_and_session(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("")
        client = ArtesianClient(backend="qdrant")
        client.memory_find(
            "query",
            limit=5,
            scope="session",
            session_id="sess-1",
            mmr=True,
        )
        called_cmd = mock_run.call_args[0][0]
        assert "--scope" in called_cmd and "session" in called_cmd
        assert "--session-id" in called_cmd and "sess-1" in called_cmd
        assert "--mmr" in called_cmd
        assert "--backend" in called_cmd and "qdrant" in called_cmd

    @patch("subprocess.run")
    def test_memory_find_mmr_lambda_overrides_mmr(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("")
        client = ArtesianClient()
        client.memory_find("q", mmr=True, mmr_lambda=0.7)
        called_cmd = mock_run.call_args[0][0]
        # --mmr-lambda implies mmr, --mmr should NOT be separately added
        assert "--mmr-lambda" in called_cmd
        assert "0.7" in called_cmd
        assert "--mmr" not in called_cmd

    @patch("subprocess.run")
    def test_memory_store_argv(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("stored memory id=x node_id=y")
        client = ArtesianClient(config="/etc/artesian.toml")
        client.memory_store(
            "The content",
            tags=["tag1", "tag2"],
            node_id="ns/key",
            scope="shared",
        )
        called_cmd = mock_run.call_args[0][0]
        assert "memory" in called_cmd and "store" in called_cmd
        assert "The content" in called_cmd
        assert "--tag" in called_cmd
        assert "tag1" in called_cmd
        assert "tag2" in called_cmd
        assert "--node-id" in called_cmd and "ns/key" in called_cmd
        assert "--config" in called_cmd and "/etc/artesian.toml" in called_cmd

    @patch("subprocess.run")
    def test_memory_answer_argv(self, mock_run: MagicMock) -> None:
        payload = {"answer": "42", "extractive": True, "sources": ["src1"]}
        mock_run.return_value = _make_completed(json.dumps(payload))
        client = ArtesianClient()
        result = client.memory_answer("What is the answer?")

        called_cmd = mock_run.call_args[0][0]
        assert "memory" in called_cmd and "answer" in called_cmd
        assert "What is the answer?" in called_cmd
        assert result["answer"] == "42"
        assert result["extractive"] is True
        assert result["sources"] == ["src1"]

    @patch("subprocess.run")
    def test_session_checkpoint_argv(self, mock_run: MagicMock) -> None:
        summary: dict[str, Any] = {
            "key": {"user_id": "u1", "session_id": "s1", "task_id": "t1"},
            "updated_at": "2026-01-01T00:00:00Z",
            "handed_off_from": None,
            "entry_count": 3,
            "token_count": 1200,
        }
        mock_run.return_value = _make_completed(json.dumps(summary))
        client = ArtesianClient()
        result = client.session_checkpoint(
            agent_id="langgraph:thread-1",
            session_id="s1",
            task_id="t1",
            current_task="checkpoint:abc:type:json:payload:deadbeef",
            next_step="resume",
        )

        called_cmd = mock_run.call_args[0][0]
        assert "session" in called_cmd and "checkpoint" in called_cmd
        assert "--agent-id" in called_cmd and "langgraph:thread-1" in called_cmd
        assert "--session" in called_cmd and "s1" in called_cmd
        assert "--task" in called_cmd and "t1" in called_cmd
        assert "--current-task" in called_cmd
        assert result["key"]["session_id"] == "s1"
        assert result["entry_count"] == 3

    @patch("subprocess.run")
    def test_session_resume_argv(self, mock_run: MagicMock) -> None:
        packet: dict[str, Any] = {
            "session": {
                "session_id": "s1",
                "task_id": "thread-1",
                "user_id": "u1",
                "handed_off_from": None,
            },
            "restored_working_state": "checkpoint:abc:type:json:payload:deadbeef",
            "goal": None,
            "invariants": [],
            "sources": [],
            "schema": [],
            "snapshot": {"schema": [], "budget_tokens": 4096, "token_count": 120, "entries": []},
        }
        mock_run.return_value = _make_completed(json.dumps(packet))
        client = ArtesianClient()
        result = client.session_resume("thread-1")

        called_cmd = mock_run.call_args[0][0]
        assert "session" in called_cmd and "resume" in called_cmd
        assert "thread-1" in called_cmd
        assert result["session"]["session_id"] == "s1"
        assert "restored_working_state" in result

    @patch("subprocess.run")
    def test_session_list_argv(self, mock_run: MagicMock) -> None:
        summaries = [
            {
                "key": {"user_id": "u1", "session_id": "s1", "task_id": "t1"},
                "updated_at": "2026-01-01T00:00:00Z",
                "handed_off_from": None,
                "entry_count": 2,
                "token_count": None,
            }
        ]
        mock_run.return_value = _make_completed(json.dumps(summaries))
        client = ArtesianClient()
        results = client.session_list(task_id="t1")

        called_cmd = mock_run.call_args[0][0]
        assert "session" in called_cmd and "list" in called_cmd
        assert "--task" in called_cmd and "t1" in called_cmd
        assert len(results) == 1
        assert results[0]["key"]["task_id"] == "t1"

    @patch("subprocess.run")
    def test_handoff_argv(self, mock_run: MagicMock) -> None:
        packet: dict[str, Any] = {
            "session": {"session_id": "s99", "task_id": "t1", "user_id": "u1"},
            "restored_working_state": "...",
        }
        mock_run.return_value = _make_completed(json.dumps(packet))
        client = ArtesianClient()
        result = client.handoff("s99", user_id="u1")

        called_cmd = mock_run.call_args[0][0]
        assert "handoff" in called_cmd and "s99" in called_cmd
        assert "--user" in called_cmd and "u1" in called_cmd
        assert result["session"]["session_id"] == "s99"

    @patch("subprocess.run")
    def test_with_config_and_root_and_binary(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("")
        client = ArtesianClient(
            binary="/usr/local/bin/artesian",
            config="/home/user/artesian.toml",
            root="/home/user/.artesian",
        )
        client.memory_find("q")
        called_cmd = mock_run.call_args[0][0]
        assert called_cmd[0] == "/usr/local/bin/artesian"
        assert "--config" in called_cmd and "/home/user/artesian.toml" in called_cmd
        assert "--root" in called_cmd and "/home/user/.artesian" in called_cmd


class TestClientErrorHandling:
    """Tests for ArtesianError raise conditions."""

    @patch("subprocess.run")
    def test_non_zero_exit_raises(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("", returncode=1)
        mock_run.return_value.stderr = "backend not reachable"
        client = ArtesianClient()
        with pytest.raises(ArtesianError) as exc_info:
            client.memory_find("q")
        assert exc_info.value.returncode == 1
        assert "backend not reachable" in exc_info.value.stderr

    @patch("subprocess.run", side_effect=FileNotFoundError)
    def test_binary_not_found_raises(self, _mock_run: MagicMock) -> None:
        client = ArtesianClient(binary="/not/a/real/binary")
        with pytest.raises(ArtesianError, match="not found"):
            client.memory_find("q")

    @patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["artesian"], timeout=30))
    def test_timeout_raises(self, _mock_run: MagicMock) -> None:
        client = ArtesianClient(timeout=30)
        with pytest.raises(ArtesianError, match="timed out"):
            client.memory_find("q")

    @patch("subprocess.run")
    def test_invalid_json_for_answer_raises(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("not json at all")
        client = ArtesianClient()
        with pytest.raises(ArtesianError, match="parse"):
            client.memory_answer("q")
