# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianClient — subprocess construction and response parsing.

All tests mock subprocess.run so no live artesian binary or backend is needed.
Tests assert BOTH command construction (argv) AND response parsing (JSON + plain text).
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
    """Unit-test the JSON and plain-text parsers in isolation (no subprocess)."""

    def test_parse_find_output_basic(self) -> None:
        raw = "0.9123\tabc-id\tmy/node\tSome content here"
        hits = _parse_find_output(raw)
        assert len(hits) == 1
        assert hits[0]["score"] == pytest.approx(0.9123, abs=1e-4)
        assert hits[0]["id"] == "abc-id"
        assert hits[0]["node_id"] == "my/node"
        assert hits[0]["content"] == "Some content here"
        assert "source" not in hits[0]

    def test_parse_find_output_skips_scope_header_and_parses_extras(self) -> None:
        raw = (
            "# scope_applied\n"
            '{"project":"demo","collection":"main"}\n'
            '0.8000\tid2\tns/k\tContent\tsource=file.md\tconfidence=0.95\tuseful_count=3\tokf={"status":"stable"}'
        )
        hits = _parse_find_output(raw)
        assert len(hits) == 1
        assert hits[0]["source"] == "file.md"
        assert hits[0]["confidence"] == pytest.approx(0.95, abs=1e-4)
        assert hits[0]["useful_count"] == 3
        assert hits[0]["okf"] == {"status": "stable"}

    def test_parse_find_output_json_array_and_envelope(self) -> None:
        items = [{"score": 0.9, "id": "id1", "node_id": "ns/k1", "content": '{"a": 1}'}]
        assert _parse_find_output(json.dumps(items)) == items
        assert _parse_find_output(json.dumps({"hits": items})) == items
        assert _parse_find_output(json.dumps({"results": items})) == items

    def test_parse_find_output_multiple_lines(self) -> None:
        raw = (
            "0.9\tid1\tns1\tFirst\n"
            "0.7\tid2\tns2\tSecond\n"
            "\n"
            "0.5\tid3\tns3\tThird"
        )
        hits = _parse_find_output(raw)
        assert len(hits) == 3

    def test_parse_find_output_malformed_line_skipped(self) -> None:
        raw = "bad-line\n0.9\tid1\tns1\tGood"
        hits = _parse_find_output(raw)
        assert len(hits) == 1
        assert hits[0]["id"] == "id1"

    def test_parse_store_output_plain_and_json(self) -> None:
        result = _parse_store_output("stored memory id=abc-123 node_id=my/node")
        assert result == {"id": "abc-123", "node_id": "my/node"}

        json_res = _parse_store_output(
            json.dumps({"id": "j-1", "node_id": "ns/j1", "generation_id": "g-1"})
        )
        assert json_res["id"] == "j-1"
        assert json_res["node_id"] == "ns/j1"
        assert json_res["generation_id"] == "g-1"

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
    def test_memory_find_v08_flags_and_json(self, mock_run: MagicMock) -> None:
        hits = [{"score": 0.85, "id": "h1", "node_id": "proj/k", "content": '{"ok": true}'}]
        mock_run.return_value = _make_completed(json.dumps({"hits": hits}))
        client = ArtesianClient(backend="qdrant", project="default-proj")
        result = client.memory_find(
            "",
            limit=5,
            scope="session",
            session_id="sess-1",
            record_kind="record",
            okf_type="Decision",
            state_key="arch.db",
            infer_mode="verbatim",
            evidence_ref="pr:42",
            expires_at="2027-01-01T00:00:00Z",
            event_start="2026-12-25T10:00:00Z",
            mmr=True,
            include_retracted=True,
            no_track_access=True,
            as_json=True,
        )
        called_cmd = mock_run.call_args[0][0]
        assert called_cmd[:4] == ["artesian", "memory", "find", ""]
        for flag, val in [
            ("--scope", "session"),
            ("--session-id", "sess-1"),
            ("--project", "default-proj"),
            ("--record-kind", "record"),
            ("--okf-type", "Decision"),
            ("--state-key", "arch.db"),
            ("--infer-mode", "verbatim"),
            ("--evidence-ref", "pr:42"),
            ("--expires-at", "2027-01-01T00:00:00Z"),
            ("--event-start", "2026-12-25T10:00:00Z"),
            ("--backend", "qdrant"),
        ]:
            idx = called_cmd.index(flag)
            assert called_cmd[idx + 1] == val
        assert "--mmr" in called_cmd
        assert "--include-retracted" in called_cmd
        assert "--no-track-access" in called_cmd
        assert "--json" in called_cmd
        assert result == hits

    @patch("subprocess.run")
    def test_memory_find_mmr_lambda_overrides_mmr(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("")
        client = ArtesianClient()
        client.memory_find("q", mmr=True, mmr_lambda=0.7)
        called_cmd = mock_run.call_args[0][0]
        assert "--mmr-lambda" in called_cmd
        assert "0.7" in called_cmd
        assert "--mmr" not in called_cmd

    @patch("subprocess.run")
    def test_memory_store_v08_flags_plain_text_compat(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("stored memory id=x node_id=ns/key")
        client = ArtesianClient(config="/etc/artesian.toml")
        result = client.memory_store(
            "The content",
            tags=["tag1", "tag2"],
            node_id="ns/key",
            scope="shared",
            project="proj-a",
            record_kind="record",
            okf_type="Runbook",
            state_key="ops.deploy",
            infer_mode="extract",
            evidence_ref="run:99",
            expires_at="2027-02-01T00:00:00Z",
            event_start="2026-12-25T12:00:00Z",
            as_json=True,
        )
        called_cmd = mock_run.call_args[0][0]
        assert "memory" in called_cmd and "store" in called_cmd
        for flag, val in [
            ("--node-id", "ns/key"),
            ("--project", "proj-a"),
            ("--record-kind", "record"),
            ("--okf-type", "Runbook"),
            ("--state-key", "ops.deploy"),
            ("--infer-mode", "extract"),
            ("--evidence-ref", "run:99"),
            ("--expires-at", "2027-02-01T00:00:00Z"),
            ("--event-start", "2026-12-25T12:00:00Z"),
            ("--config", "/etc/artesian.toml"),
        ]:
            idx = called_cmd.index(flag)
            assert called_cmd[idx + 1] == val
        assert "--json" in called_cmd
        assert result == {"id": "x", "node_id": "ns/key"}

    @patch("subprocess.run")
    def test_memory_retract_and_forget(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed(
            "retracted node_id=ns/k state=Retracted supersede_node_id=sup/1"
        )
        client = ArtesianClient()
        res = client.memory_retract("ns/k", reason="deleted", confirm=True)
        cmd = mock_run.call_args[0][0]
        assert cmd[:4] == ["artesian", "memory", "retract", "ns/k"]
        assert "--reason" in cmd and "deleted" in cmd
        assert "--confirm" in cmd
        assert res["node_id"] == "ns/k"

        mock_run.return_value = _make_completed(
            "forgot node_id=ns/k deleted_points=1 scrubbed_artifacts=0 audit_recorded=true"
        )
        fres = client.memory_forget("ns/k", reason="hard delete", confirm=True)
        fcmd = mock_run.call_args[0][0]
        assert fcmd[:4] == ["artesian", "memory", "forget", "ns/k"]
        assert "--confirm" in fcmd
        assert fres["deleted_points"] == "1"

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
    def test_session_checkpoint_governed_argv(self, mock_run: MagicMock) -> None:
        summary: dict[str, Any] = {
            "status": "admitted",
            "revision": "rev-1",
            "packet": {"session": {"session_id": "s1", "task_id": "t1"}},
        }
        mock_run.return_value = _make_completed(json.dumps(summary))
        client = ArtesianClient(project="demo")
        result = client.session_checkpoint(
            agent_id="langgraph:thread-1",
            session_id="s1",
            task_id="t1",
            current_task="Save checkpoint",
            request_id="req-1",
            branch="main",
            expected_revision="rev-0",
            entry_id="cp-1",
            entry_content='{"schema":"artesian.langgraph.checkpoint.v2"}',
            as_json=True,
        )

        called_cmd = mock_run.call_args[0][0]
        for flag, val in [
            ("--agent-id", "langgraph:thread-1"),
            ("--project", "demo"),
            ("--session", "s1"),
            ("--task", "t1"),
            ("--request-id", "req-1"),
            ("--branch", "main"),
            ("--expected-revision", "rev-0"),
            ("--entry-id", "cp-1"),
        ]:
            idx = called_cmd.index(flag)
            assert called_cmd[idx + 1] == val
        assert "--entry-content" in called_cmd
        assert "--json" in called_cmd
        assert result["revision"] == "rev-1"

    @patch("subprocess.run")
    def test_session_resume_with_branch_and_lifecycle(self, mock_run: MagicMock) -> None:
        packet: dict[str, Any] = {
            "revision": "rev-2",
            "session": {"session_id": "s1", "task_id": "thread-1", "user_id": "u1"},
        }
        mock_run.return_value = _make_completed(json.dumps(packet))
        client = ArtesianClient()
        res = client.session_resume("thread-1", branch="review")
        cmd = mock_run.call_args[0][0]
        assert cmd[:4] == ["artesian", "session", "resume", "thread-1"]
        assert "--branch" in cmd and "review" in cmd
        assert res["revision"] == "rev-2"

        mock_run.return_value = _make_completed(json.dumps({"status": "archived"}))
        lc = client.session_lifecycle(
            "archive",
            session_id="s1",
            branch="review",
            request_id="arch-1",
            expected_revision="rev-2",
            user_id="u1",
            task_id="thread-1",
        )
        lcmd = mock_run.call_args[0][0]
        assert lcmd[:4] == ["artesian", "session", "lifecycle", "archive"]
        assert "--expected-revision" in lcmd and "rev-2" in lcmd
        assert lc["status"] == "archived"

    @patch("subprocess.run")
    def test_session_list_and_handoff_argv(self, mock_run: MagicMock) -> None:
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
        assert len(results) == 1

        packet: dict[str, Any] = {
            "session": {"session_id": "s99", "task_id": "t1", "user_id": "u1"},
            "restored_working_state": "...",
        }
        mock_run.return_value = _make_completed(json.dumps(packet))
        result = client.handoff("s99", user_id="u1")
        called_cmd = mock_run.call_args[0][0]
        assert "handoff" in called_cmd and "s99" in called_cmd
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
