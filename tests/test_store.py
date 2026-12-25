# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianStore — unique node_id, delete, list_namespaces, TTL, timestamps."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from artesian_langchain.client import ArtesianClient
from artesian_langchain.store import (
    ArtesianStore,
    _item_node_id,
    _make_content,
    _namespace_to_node_id,
    _parse_rfc3339,
)


class TestHelpers:
    def test_namespace_and_item_node_id(self) -> None:
        assert _namespace_to_node_id(("a", "b", "c")) == "a/b/c"
        assert _namespace_to_node_id(()) == ""
        assert _item_node_id(("a", "b"), "k1") == "a/b/k1"
        assert _item_node_id((), "k1") == "k1"

    def test_make_content_roundtrip(self) -> None:
        value = {"key": "val", "num": 42}
        assert json.loads(_make_content(value)) == value


class TestArtesianStore:
    @pytest.fixture()
    def mock_client(self) -> MagicMock:
        return MagicMock()

    @pytest.fixture()
    def store(self, mock_client: MagicMock) -> ArtesianStore:
        return ArtesianStore(
            client=mock_client,
            default_scope="shared",
            agent_id="test-agent",
            project="demo",
        )

    def test_put_uses_unique_node_id_and_real_timestamps(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        before = datetime.now(timezone.utc)
        store.put(("ns", "sub"), "key1", {"data": "hello"})
        store.put(("ns", "sub"), "key2", {"data": "world"})
        after = datetime.now(timezone.utc)

        assert mock_client.memory_store.call_count == 2
        c1 = mock_client.memory_store.call_args_list[0]
        c2 = mock_client.memory_store.call_args_list[1]
        assert c1[1]["node_id"] == "ns/sub/key1"
        assert c2[1]["node_id"] == "ns/sub/key2"
        assert c1[1]["project"] == "demo"
        assert c1[1]["scope"] == "shared"
        assert c1[1]["agent_id"] == "test-agent"
        assert "key1" in c1[1]["tags"]
        assert "expires_at" not in c1[1]

        event_start = _parse_rfc3339(c1[1]["event_start"])
        assert event_start is not None
        assert before - timedelta(seconds=2) <= event_start <= after + timedelta(seconds=2)
        assert event_start.year >= 2026

    def test_put_maps_ttl_minutes_to_expires_at(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        store.put(("user",), "pref", {"theme": "dark"}, ttl=30)
        kwargs = mock_client.memory_store.call_args[1]
        event_start = _parse_rfc3339(kwargs["event_start"])
        expires_at = _parse_rfc3339(kwargs["expires_at"])
        assert event_start is not None
        assert expires_at is not None
        assert (expires_at - event_start).total_seconds() == pytest.approx(1800, abs=1)

    def test_get_uses_exact_item_node_id_and_real_timestamps(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            {
                "score": 0.99,
                "id": "sha-1",
                "node_id": "ns/sub/mykey",
                "content": json.dumps({"data": "hello"}),
            }
        ]
        item = store.get(("ns", "sub"), "mykey")
        call_args = mock_client.memory_find.call_args
        assert call_args[0][0] == ""
        assert call_args[1]["node_id"] == "ns/sub/mykey"
        assert item is not None
        assert item.value == {"data": "hello"}
        assert item.created_at.year >= 2026
        assert item.updated_at.year >= 2026
        assert item.created_at.tzinfo is not None

    def test_get_parses_returned_rfc3339_timestamps(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            {
                "score": 0.99,
                "id": "sha-1",
                "node_id": "ns/sub/mykey",
                "content": json.dumps({"data": "hello"}),
                "created_at": "2026-12-01T10:00:00Z",
                "updated_at": "2026-12-02T11:30:00Z",
            }
        ]
        item = store.get(("ns", "sub"), "mykey")
        assert item is not None
        assert item.created_at == datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        assert item.updated_at == datetime(2026, 12, 2, 11, 30, tzinfo=timezone.utc)

    def test_get_returns_none_when_no_matching_hit(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            {"score": 0.5, "id": "x", "node_id": "other/ns/k", "content": "{}"}
        ]
        assert store.get(("ns", "sub"), "mykey") is None

    def test_search_uses_empty_query_when_none_and_filters_prefix(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            {"score": 0.9, "id": "h1", "node_id": "ns/sub/k1", "content": '{"val": 1}'},
            {"score": 0.8, "id": "h2", "node_id": "other/k2", "content": '{"val": 2}'},
        ]
        results = store.search(("ns",), query=None, limit=5)
        call_args = mock_client.memory_find.call_args
        assert call_args[0][0] == ""
        assert "node_id" not in call_args[1]
        assert len(results) == 1
        assert results[0].namespace == ("ns", "sub")
        assert results[0].key == "k1"
        assert results[0].value == {"val": 1}
        assert results[0].created_at.year >= 2026

    def test_search_applies_filter_and_offset(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            {"score": 0.9, "id": "h1", "node_id": "ns/k1", "content": '{"kind": "a"}'},
            {"score": 0.8, "id": "h2", "node_id": "ns/k2", "content": '{"kind": "b"}'},
            {"score": 0.7, "id": "h3", "node_id": "ns/k3", "content": '{"kind": "a"}'},
        ]
        results = store.search(("ns",), query="q", filter={"kind": "a"}, limit=1, offset=1)
        assert len(results) == 1
        assert results[0].key == "k3"

    def test_delete_soft_retracts_by_default(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        store.delete(("ns", "sub"), "k1")
        mock_client.memory_retract.assert_called_once_with(
            "ns/sub/k1", reason="langgraph store delete", confirm=False
        )
        mock_client.memory_forget.assert_not_called()

    def test_delete_hard_forget_when_opted_in(self, mock_client: MagicMock) -> None:
        store = ArtesianStore(client=mock_client, hard_delete=True)
        store.delete(("ns",), "k1")
        mock_client.memory_forget.assert_called_once_with(
            "ns/k1", reason="langgraph store delete", confirm=True
        )

    def test_list_namespaces_filters_prefix_suffix_depth(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = [
            {"score": 1.0, "id": "1", "node_id": "org/team-a/prefs/ui", "content": "{}"},
            {"score": 1.0, "id": "2", "node_id": "org/team-a/prefs/lang", "content": "{}"},
            {"score": 1.0, "id": "3", "node_id": "org/team-b/notes/n1", "content": "{}"},
            {"score": 1.0, "id": "4", "node_id": "other/notes/n2", "content": "{}"},
        ]
        assert store.list_namespaces() == [
            ("org", "team-a", "prefs"),
            ("org", "team-b", "notes"),
            ("other", "notes"),
        ]
        assert store.list_namespaces(prefix=("org",)) == [
            ("org", "team-a", "prefs"),
            ("org", "team-b", "notes"),
        ]
        assert store.list_namespaces(suffix=("notes",)) == [
            ("org", "team-b", "notes"),
            ("other", "notes"),
        ]
        assert store.list_namespaces(prefix=("org",), max_depth=2) == [
            ("org", "team-a"),
            ("org", "team-b"),
        ]

    @pytest.mark.asyncio
    async def test_async_delegates(self, store: ArtesianStore, mock_client: MagicMock) -> None:
        mock_client.memory_store.return_value = {"id": "x", "node_id": "ns/k"}
        mock_client.memory_find.return_value = []
        await store.aput(("ns",), "k", {"v": 1})
        assert await store.asearch(("ns",), query="q") == []
        await store.adelete(("ns",), "k")
        mock_client.memory_store.assert_called_once()
        mock_client.memory_retract.assert_called_once()

    @patch("subprocess.run")
    def test_mocked_cli_put_search_delete_integration(self, mock_run: MagicMock) -> None:
        completed = MagicMock(spec=subprocess.CompletedProcess)
        completed.returncode = 0
        completed.stderr = ""
        completed.stdout = "stored memory id=sha1 node_id=user/prefs/ui"
        mock_run.return_value = completed

        store = ArtesianStore(client=ArtesianClient(project="app"), default_scope="shared")
        store.put(("user", "prefs"), "ui", {"theme": "dark"}, ttl=15)
        store_cmd = mock_run.call_args[0][0]
        assert "--node-id" in store_cmd
        assert store_cmd[store_cmd.index("--node-id") + 1] == "user/prefs/ui"
        assert "--expires-at" in store_cmd
        assert "--event-start" in store_cmd
        assert "--project" in store_cmd and "app" in store_cmd

        completed.stdout = (
            '# scope_applied\n{"project":"app"}\n'
            '0.9\tsha1\tuser/prefs/ui\t{"theme":"dark"}'
        )
        items = store.search(("user",), query=None)
        find_cmd = mock_run.call_args[0][0]
        assert find_cmd[:4] == ["artesian", "memory", "find", ""]
        assert len(items) == 1
        assert items[0].key == "ui"
        assert items[0].value == {"theme": "dark"}
        assert items[0].created_at.year >= 2026
