# SPDX-License-Identifier: Apache-2.0
"""Tests for ArtesianContextMiddleware — Write / Select / Compress / Isolate."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from langgraph.store.base import SearchItem

from artesian_langchain.middleware import (
    ArtesianContextMiddleware,
    ContextMiddlewareConfig,
)


def _search_item(key: str, text: str, ns: tuple[str, ...] = ("task", "1")) -> SearchItem:
    now = datetime.now(timezone.utc)
    return SearchItem(
        namespace=ns,
        key=key,
        value={"text": text},
        created_at=now,
        updated_at=now,
        score=0.9,
    )


class TestArtesianContextMiddleware:
    def test_write_and_select_delegate_to_store(self) -> None:
        mock_store = MagicMock()
        mock_store.search.return_value = [_search_item("k1", "alpha")]
        cfg = ContextMiddlewareConfig(namespace=("task", "1"), select_limit=4, max_tokens=200)
        mw = ArtesianContextMiddleware(store=mock_store, config=cfg)

        key = mw.write({"text": "hello"}, key="k1", ttl=15)
        assert key == "k1"
        mock_store.put.assert_called_once_with(("task", "1"), "k1", {"text": "hello"}, ttl=15)

        items = mw.select("hello")
        mock_store.search.assert_called_once_with(
            ("task", "1"), query="hello", filter=None, limit=4
        )
        assert len(items) == 1

    def test_compress_deduplicates_and_enforces_token_budget(self) -> None:
        mw = ArtesianContextMiddleware(
            store=MagicMock(),
            config=ContextMiddlewareConfig(max_tokens=15),
        )
        items = [
            _search_item("a", "first unique note"),
            _search_item("a", "First   Unique Note"),
            _search_item("b", "x" * 200),
            _search_item("c", "short"),
        ]
        packed = mw.compress(items)
        assert "[a] first unique note" in packed.text
        assert "[b]" not in packed.text
        assert packed.items_kept == 2
        assert packed.items_dropped == 2
        assert packed.estimated_tokens <= 15

    def test_isolate_scopes_namespace_and_agent_id(self) -> None:
        mock_client = MagicMock()
        mw = ArtesianContextMiddleware(
            client=mock_client,
            config=ContextMiddlewareConfig(
                namespace=("task", "1"),
                scope="session",
                agent_id="parent",
                project="proj",
            ),
        )
        child = mw.isolate("reviewer")
        assert child.config.namespace == ("task", "1", "subagent", "reviewer")
        assert child.config.agent_id == "reviewer"
        assert child.config.project == "proj"

        child.write({"text": "review note"}, key="r1")
        kwargs = mock_client.memory_store.call_args[1]
        assert kwargs["node_id"] == "task/1/subagent/reviewer/r1"
        assert kwargs["agent_id"] == "reviewer"
        assert kwargs["project"] == "proj"

    def test_as_node_selects_and_compresses(self) -> None:
        mock_store = MagicMock()
        mock_store.search.return_value = [_search_item("k1", "compact fact")]
        mw = ArtesianContextMiddleware(
            store=mock_store,
            config=ContextMiddlewareConfig(namespace=("task", "2"), agent_id="planner"),
        )
        node = mw.as_node(query_key="q", output_key="ctx")
        out = node({"q": "facts"})
        assert out["ctx"] == "[k1] compact fact"
        assert out["ctx_meta"]["items_kept"] == 1
        assert out["ctx_meta"]["agent_id"] == "planner"

    @pytest.mark.asyncio
    async def test_async_write_and_select(self) -> None:
        mock_store = MagicMock()
        mock_store.search.return_value = []
        mw = ArtesianContextMiddleware(store=mock_store)
        await mw.awrite({"text": "hi"}, key="k2")
        assert await mw.aselect("hi") == []
        mock_store.put.assert_called_once()
