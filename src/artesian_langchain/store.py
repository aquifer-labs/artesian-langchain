# SPDX-License-Identifier: Apache-2.0
"""ArtesianStore: LangGraph BaseStore backed by Artesian governed memory.

Recall and commit both pass through Artesian's qualify-gate and hybrid retrieval
rather than writing directly to a vector store. This means every put() is
subject to Artesian's governance rules (deduplication, scoring, eviction policy)
and every search() uses Artesian's MMR-capable hybrid retrieval.

CLI commands used:
  - search()  → `artesian memory find <query>`  (plain-text tab-separated output)
  - put()     → `artesian memory store <content>` with --node-id <ns/key> and --tag
  - get()     → `artesian memory find <key>` filtered to node_id match
  - delete()  → not directly supported by CLI; raises NotImplementedError
  - list_namespaces() → not supported by CLI; raises NotImplementedError
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from langgraph.store.base import BaseStore, Item, Op, Result, SearchItem

from artesian_langchain.client import ArtesianClient

# Sentinel datetime used when Artesian doesn't provide timestamps.
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

# NotProvided sentinel — imported for the put() index type (Literal[False] | list | None).
# Only used for documentation/type hints; the actual value is never referenced at runtime.
_NOT_PROVIDED: object = None


def _namespace_to_node_id(namespace: tuple[str, ...]) -> str:
    """Convert a tuple namespace to a slash-joined node_id string."""
    return "/".join(namespace)


def _make_content(value: dict[str, Any]) -> str:
    """Serialize a LangGraph value dict to the string stored in Artesian."""
    return json.dumps(value, ensure_ascii=False)


def _parse_content(content: str) -> dict[str, Any]:
    """Attempt to deserialize an Artesian content string back to a dict."""
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
        return {"value": parsed}
    except (json.JSONDecodeError, ValueError):
        return {"value": content}


def _hit_to_search_item(hit: dict[str, Any], namespace: tuple[str, ...]) -> SearchItem:
    """Convert an Artesian find hit dict to a LangGraph SearchItem."""
    return SearchItem(
        namespace=namespace,
        key=hit.get("id", ""),
        value=_parse_content(hit.get("content", "")),
        created_at=_EPOCH,
        updated_at=_EPOCH,
        score=hit.get("score"),
    )


def _hit_to_item(hit: dict[str, Any], namespace: tuple[str, ...], key: str) -> Item:
    """Convert an Artesian find hit dict to a LangGraph Item."""
    return Item(
        namespace=namespace,
        key=key,
        value=_parse_content(hit.get("content", "")),
        created_at=_EPOCH,
        updated_at=_EPOCH,
    )


class ArtesianStore(BaseStore):
    """LangGraph long-term memory store backed by Artesian governed memory.

    Unlike a raw vector store, every write is subject to Artesian's qualify-gate
    (deduplication, scoring, governance rules) and every search uses Artesian's
    hybrid retrieval with optional MMR diversification.

    Args:
        client: An ArtesianClient instance. Created with defaults if not provided.
        default_scope: Artesian memory scope for all operations ("shared", "agent",
            "session", "task"). Defaults to "shared".
        agent_id: Optional Artesian agent identifier threaded into store/find calls.
        mmr: Enable MMR diversification on search queries. Defaults to False.
    """

    def __init__(
        self,
        client: ArtesianClient | None = None,
        *,
        default_scope: str = "shared",
        agent_id: str | None = None,
        mmr: bool = False,
    ) -> None:
        self._client = client or ArtesianClient()
        self._scope = default_scope
        self._agent_id = agent_id
        self._mmr = mmr

    # ------------------------------------------------------------------
    # Core batch interface (sync) — the only truly abstract methods
    # ------------------------------------------------------------------

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute a batch of store operations synchronously."""
        results: list[Result] = []
        for op in ops:
            results.append(self._dispatch(op))
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute a batch of store operations asynchronously via asyncio.to_thread."""
        ops_list = list(ops)
        return await asyncio.to_thread(self.batch, ops_list)

    # ------------------------------------------------------------------
    # Convenience methods (sync) — signatures match BaseStore exactly
    # ------------------------------------------------------------------

    def get(  # type: ignore[override]
        self,
        namespace: tuple[str, ...],
        key: str,
        *,
        refresh_ttl: bool | None = None,  # noqa: ARG002
    ) -> Item | None:
        """Retrieve a single item by (namespace, key) via `artesian memory find`."""
        node_id = _namespace_to_node_id(namespace)
        hits = self._client.memory_find(
            key,
            limit=20,
            node_id=node_id,
            scope=self._scope,
            agent_id=self._agent_id,
        )
        for hit in hits:
            if hit.get("node_id") == node_id:
                return _hit_to_item(hit, namespace, key)
        return None

    def put(  # type: ignore[override]
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
        index: Literal[False] | list[str] | None = None,  # noqa: ARG002
        *,
        ttl: float | None = None,  # noqa: ARG002
    ) -> None:
        """Store an item via `artesian memory store`.

        The (namespace, key) pair is encoded as: node_id=<ns_joined>, tag=<key>.
        The ttl and index parameters are accepted for API compatibility but
        not forwarded to Artesian (TTL is managed by Artesian's eviction policy).
        """
        node_id = _namespace_to_node_id(namespace)
        content = _make_content(value)
        self._client.memory_store(
            content,
            node_id=node_id,
            tags=[key],
            scope=self._scope,
            agent_id=self._agent_id,
        )

    def delete(self, namespace: tuple[str, ...], key: str) -> None:  # noqa: ARG002
        """Delete is not directly supported by the Artesian CLI."""
        raise NotImplementedError(
            "ArtesianStore does not support delete via the CLI transport. "
            "Use `artesian memory evict` or the Artesian MCP tool directly."
        )

    def search(  # type: ignore[override]
        self,
        namespace_prefix: tuple[str, ...],
        /,
        *,
        query: str | None = None,
        filter: dict[str, Any] | None = None,  # noqa: ARG002
        limit: int = 10,
        offset: int = 0,  # noqa: ARG002
        refresh_ttl: bool | None = None,  # noqa: ARG002
    ) -> list[SearchItem]:
        """Search memories via `artesian memory find`.

        Args:
            namespace_prefix: Namespace prefix — joined as the node_id scope.
            query: Natural-language query passed to `artesian memory find`.
            filter: Not supported by CLI transport; silently ignored.
            limit: Maximum number of results.
            offset: Not supported by CLI; silently ignored.
            refresh_ttl: Not applicable; silently ignored.
        """
        if query is None:
            query = "*"
        node_id = _namespace_to_node_id(namespace_prefix) if namespace_prefix else None
        hits = self._client.memory_find(
            query,
            limit=limit,
            node_id=node_id,
            scope=self._scope,
            agent_id=self._agent_id,
            mmr=self._mmr,
        )
        return [_hit_to_search_item(h, namespace_prefix) for h in hits]

    def list_namespaces(  # type: ignore[override]
        self,
        *,
        prefix: tuple[str, ...] | None = None,  # noqa: ARG002
        suffix: tuple[str, ...] | None = None,  # noqa: ARG002
        max_depth: int | None = None,  # noqa: ARG002
        limit: int = 100,  # noqa: ARG002
        offset: int = 0,  # noqa: ARG002
    ) -> list[tuple[str, ...]]:
        """Namespace enumeration is not supported by the Artesian CLI transport."""
        raise NotImplementedError(
            "ArtesianStore does not support list_namespaces via the CLI transport. "
            "Namespaces are implicit in node_id prefixes stored in Artesian."
        )

    # ------------------------------------------------------------------
    # Async convenience methods — signatures match BaseStore exactly
    # ------------------------------------------------------------------

    async def aget(  # type: ignore[override]
        self,
        namespace: tuple[str, ...],
        key: str,
        *,
        refresh_ttl: bool | None = None,
    ) -> Item | None:
        return await asyncio.to_thread(self.get, namespace, key, refresh_ttl=refresh_ttl)

    async def aput(  # type: ignore[override]
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
        index: Literal[False] | list[str] | None = None,
        *,
        ttl: float | None = None,
    ) -> None:
        await asyncio.to_thread(self.put, namespace, key, value, index, ttl=ttl)

    async def adelete(self, namespace: tuple[str, ...], key: str) -> None:
        await asyncio.to_thread(self.delete, namespace, key)

    async def asearch(  # type: ignore[override]
        self,
        namespace_prefix: tuple[str, ...],
        /,
        *,
        query: str | None = None,
        filter: dict[str, Any] | None = None,
        limit: int = 10,
        offset: int = 0,
        refresh_ttl: bool | None = None,
    ) -> list[SearchItem]:
        return await asyncio.to_thread(
            self.search,
            namespace_prefix,
            query=query,
            filter=filter,
            limit=limit,
            offset=offset,
            refresh_ttl=refresh_ttl,
        )

    # ------------------------------------------------------------------
    # Internal dispatch for batch()
    # ------------------------------------------------------------------

    def _dispatch(self, op: Op) -> Result:
        """Dispatch a single Op to the appropriate method."""
        from langgraph.store.base import (  # type: ignore[attr-defined]
            GetOp,
            ListNamespacesOp,
            PutOp,
            SearchOp,
        )

        if isinstance(op, GetOp):
            return self.get(op.namespace, op.key)
        elif isinstance(op, PutOp):
            self.put(op.namespace, op.key, op.value or {}, op.index)
            return None
        elif isinstance(op, SearchOp):
            return self.search(
                op.namespace_prefix,
                query=op.query,
                filter=op.filter,
                limit=op.limit,
                offset=op.offset,
            )
        elif isinstance(op, ListNamespacesOp):
            # MatchCondition.path holds the namespace path tuple
            prefix_path: tuple[str, ...] | None = None
            if op.match_conditions:
                prefix_path = op.match_conditions[0].path  # type: ignore[attr-defined]
            return self.list_namespaces(
                prefix=prefix_path,
                max_depth=op.max_depth,
                limit=op.limit,
                offset=op.offset,
            )
        else:
            raise ValueError(f"Unsupported operation type: {type(op)}")

    # ------------------------------------------------------------------
    # Iterator interface for completeness
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[Item]:  # type: ignore[override]
        raise NotImplementedError("ArtesianStore does not support iteration.")

    def __len__(self) -> int:
        raise NotImplementedError("ArtesianStore does not support len().")

    # Required by BaseStore abstract interface
    def _get_batch(self, ops: Sequence[Any]) -> list[Any]:  # type: ignore[override]
        return self.batch(ops)
