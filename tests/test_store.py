# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianStore — command construction and response mapping.

The ArtesianClient is mocked so no live artesian binary or backend is needed.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from artesian_langchain.store import ArtesianStore, _make_content, _namespace_to_node_id


class TestHelpers:
    def test_namespace_to_node_id(self) -> None:
        assert _namespace_to_node_id(("a", "b", "c")) == "a/b/c"
        assert _namespace_to_node_id(()) == ""
        assert _namespace_to_node_id(("single",)) == "single"

    def test_make_content_roundtrip(self) -> None:
        import json

        value = {"key": "val", "num": 42}
        assert json.loads(_make_content(value)) == value


class TestArtesianStore:
    @pytest.fixture()
    def mock_client(self) -> MagicMock:
        return MagicMock()

    @pytest.fixture()
    def store(self, mock_client: MagicMock) -> ArtesianStore:
        return ArtesianStore(client=mock_client, default_scope="shared", agent_id="test-agent")

    def test_put_calls_memory_store(self, store: ArtesianStore, mock_client: MagicMock) -> None:
        store.put(("ns", "sub"), "mykey", {"data": "hello"})
        mock_client.memory_store.assert_called_once()
        call_kwargs = mock_client.memory_store.call_args
        # first positional arg is the JSON content
        content_arg = call_kwargs[0][0]
        assert '"data"' in content_arg
        assert '"hello"' in content_arg
        # keyword args
        assert call_kwargs[1]["node_id"] == "ns/sub"
        assert "mykey" in call_kwargs[1]["tags"]
        assert call_kwargs[1]["scope"] == "shared"
        assert call_kwargs[1]["agent_id"] == "test-agent"

    def test_get_calls_memory_find_with_node_id(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        import json

        mock_client.memory_find.return_value = [
            {
                "score": 0.99,
                "id": "mykey",
                "node_id": "ns/sub",
                "content": json.dumps({"data": "hello"}),
            }
        ]
        item = store.get(("ns", "sub"), "mykey")
        mock_client.memory_find.assert_called_once()
        call_kwargs = mock_client.memory_find.call_args
        assert call_kwargs[1]["node_id"] == "ns/sub"
        assert item is not None
        assert item.value == {"data": "hello"}

    def test_get_returns_none_when_no_matching_hit(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        # Return a hit with a different node_id
        mock_client.memory_find.return_value = [
            {"score": 0.5, "id": "x", "node_id": "other/ns", "content": "{}"}
        ]
        item = store.get(("ns", "sub"), "mykey")
        assert item is None

    def test_search_calls_memory_find(self, store: ArtesianStore, mock_client: MagicMock) -> None:
        mock_client.memory_find.return_value = [
            {"score": 0.8, "id": "r1", "node_id": "ns", "content": '{"val": 1}'}
        ]
        results = store.search(("ns",), query="something", limit=5)
        mock_client.memory_find.assert_called_once()
        call_kwargs = mock_client.memory_find.call_args
        assert call_kwargs[0][0] == "something"
        assert call_kwargs[1]["limit"] == 5
        assert call_kwargs[1]["node_id"] == "ns"
        assert len(results) == 1
        assert results[0].value == {"val": 1}
        assert results[0].score == pytest.approx(0.8, abs=1e-4)

    def test_search_uses_star_query_when_none(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = []
        store.search(("ns",), query=None)
        call_kwargs = mock_client.memory_find.call_args
        assert call_kwargs[0][0] == "*"

    def test_delete_raises_not_implemented(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        with pytest.raises(NotImplementedError):
            store.delete(("ns",), "key")

    def test_list_namespaces_raises_not_implemented(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        with pytest.raises(NotImplementedError):
            store.list_namespaces()

    @pytest.mark.asyncio
    async def test_aput_delegates_to_put(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_store.return_value = {"id": "x", "node_id": "y"}
        await store.aput(("ns",), "k", {"v": 1})
        mock_client.memory_store.assert_called_once()

    @pytest.mark.asyncio
    async def test_asearch_delegates_to_search(
        self, store: ArtesianStore, mock_client: MagicMock
    ) -> None:
        mock_client.memory_find.return_value = []
        results = await store.asearch(("ns",), query="q")
        assert results == []
