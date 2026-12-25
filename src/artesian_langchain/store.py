# SPDX-License-Identifier: Apache-2.0
"""ArtesianStore: LangGraph BaseStore backed by Artesian governed memory.

Every write is routed through `artesian memory store` (`store_canonical`) with
a unique `node_id = "<namespace>/<key>"` to avoid CAS collisions across keys
sharing a namespace, real RFC 3339 timestamps, and optional `ttl -> expires_at`
mapping. Reads route through `artesian memory find` (using filter-only empty
query when `query=None`), and deletes default to auditable soft-retraction via
`artesian memory retract` (or hard deletion via `memory forget` when opted in).

Note on governance semantics:
  - Default non-session writes (`scope="shared"`, `"agent"`, `"task"`) go
    through `store_canonical` with configured tag schema, degraded-text quality
    policy, and provenance stamping — they do NOT run `QualifyGate`.
  - Session-scoped writes (`scope="session"`) additionally pass through
    `qualify_session_store` for working-entry qualification receipts.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from langgraph.store.base import BaseStore, Item, Op, Result, SearchItem

from artesian_langchain.client import ArtesianClient


def _namespace_to_node_id(namespace: tuple[str, ...]) -> str:
    """Convert a tuple namespace to a slash-joined node_id prefix."""
    return "/".join(namespace)


def _item_node_id(namespace: tuple[str, ...], key: str) -> str:
    """Build a unique Artesian node_id for a (namespace, key) item."""
    ns_path = _namespace_to_node_id(namespace)
    return f"{ns_path}/{key}" if ns_path else key


def _node_id_to_parts(node_id: str) -> tuple[str, ...]:
    """Split a slash-delimited node_id into non-empty path segments."""
    return tuple(part for part in node_id.split("/") if part)


def _format_rfc3339(dt: datetime) -> str:
    """Format a datetime as an RFC 3339 UTC timestamp string ending in 'Z'."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_rfc3339(value: Any) -> datetime | None:
    """Parse an RFC 3339 timestamp string into a timezone-aware datetime."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _extract_timestamps(hit: dict[str, Any]) -> tuple[datetime, datetime]:
    """Extract real (created_at, updated_at) timestamps from a hit dict.

    Falls back to the current UTC time when the CLI output omits timestamps
    (never emits an epoch sentinel).
    """
    raw_meta = hit.get("metadata")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    raw_okf = hit.get("okf")
    okf: dict[str, Any] = raw_okf if isinstance(raw_okf, dict) else {}
    created = (
        _parse_rfc3339(hit.get("created_at"))
        or _parse_rfc3339(meta.get("created_at"))
        or _parse_rfc3339(hit.get("event_start"))
        or _parse_rfc3339(meta.get("event_start"))
        or _parse_rfc3339(okf.get("created_at"))
    )
    updated = (
        _parse_rfc3339(hit.get("updated_at"))
        or _parse_rfc3339(meta.get("updated_at"))
        or _parse_rfc3339(okf.get("updated_at"))
    )
    if created is None and updated is None:
        now = _now_utc()
        return now, now
    if created is None:
        assert updated is not None
        return updated, updated
    if updated is None:
        return created, created
    return created, updated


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


def _matches_namespace_prefix(node_id: str, namespace_prefix: tuple[str, ...]) -> bool:
    """Return True if node_id belongs to namespace_prefix."""
    if not namespace_prefix:
        return True
    prefix = _namespace_to_node_id(namespace_prefix)
    return node_id == prefix or node_id.startswith(f"{prefix}/")


def _split_namespace_and_key(
    hit: dict[str, Any], namespace_prefix: tuple[str, ...]
) -> tuple[tuple[str, ...], str]:
    """Derive (namespace, key) for a SearchItem from a hit's node_id."""
    node_id = str(hit.get("node_id", ""))
    parts = _node_id_to_parts(node_id)
    if len(parts) > 1:
        return parts[:-1], parts[-1]
    if namespace_prefix:
        return namespace_prefix, parts[0] if parts else str(hit.get("id", ""))
    return (), str(hit.get("id", ""))


def _matches_filter(value: dict[str, Any], filter_spec: dict[str, Any] | None) -> bool:
    """Simple client-side filter matcher for LangGraph equality/$eq specs."""
    if not filter_spec:
        return True
    for field_name, expected in filter_spec.items():
        actual = value.get(field_name)
        if isinstance(expected, dict) and "$eq" in expected:
            if actual != expected["$eq"]:
                return False
        elif actual != expected:
            return False
    return True


def _hit_to_search_item(hit: dict[str, Any], namespace_prefix: tuple[str, ...]) -> SearchItem:
    """Convert an Artesian find hit dict to a LangGraph SearchItem."""
    ns, key = _split_namespace_and_key(hit, namespace_prefix)
    created_at, updated_at = _extract_timestamps(hit)
    return SearchItem(
        namespace=ns,
        key=key,
        value=_parse_content(str(hit.get("content", ""))),
        created_at=created_at,
        updated_at=updated_at,
        score=hit.get("score"),
    )


def _hit_to_item(hit: dict[str, Any], namespace: tuple[str, ...], key: str) -> Item:
    """Convert an Artesian find hit dict to a LangGraph Item."""
    created_at, updated_at = _extract_timestamps(hit)
    return Item(
        namespace=namespace,
        key=key,
        value=_parse_content(str(hit.get("content", ""))),
        created_at=created_at,
        updated_at=updated_at,
    )


class ArtesianStore(BaseStore):
    """LangGraph long-term memory store backed by Artesian governed memory.

    Args:
        client: An ArtesianClient instance. Created with defaults if not provided.
        default_scope: Artesian memory scope ("shared", "agent", "session", "task").
            Defaults to "shared".
        agent_id: Optional Artesian agent identifier threaded into store/find calls.
        project: Optional Artesian project scope passed as --project.
        mmr: Enable MMR diversification on search queries. Defaults to False.
        hard_delete: If True, ``delete()`` calls ``artesian memory forget --confirm``.
            Defaults to False (uses soft, auditable ``artesian memory retract``).
        confirm_delete: Pass ``--confirm`` to ``memory retract``. Defaults to False.
    """

    def __init__(
        self,
        client: ArtesianClient | None = None,
        *,
        default_scope: str = "shared",
        agent_id: str | None = None,
        project: str | None = None,
        mmr: bool = False,
        hard_delete: bool = False,
        confirm_delete: bool = False,
    ) -> None:
        self._client = client or ArtesianClient()
        self._scope = default_scope
        self._agent_id = agent_id
        self._project = project
        self._mmr = mmr
        self._hard_delete = hard_delete
        self._confirm_delete = confirm_delete

    def _project_kw(self) -> dict[str, Any]:
        return {"project": self._project} if self._project is not None else {}

    # ------------------------------------------------------------------
    # Core batch interface (sync)
    # ------------------------------------------------------------------

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute a batch of store operations synchronously."""
        return [self._dispatch(op) for op in ops]

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute a batch of store operations asynchronously via asyncio.to_thread."""
        ops_list = list(ops)
        return await asyncio.to_thread(self.batch, ops_list)

    # ------------------------------------------------------------------
    # Convenience methods (sync)
    # ------------------------------------------------------------------

    def get(  # type: ignore[override]
        self,
        namespace: tuple[str, ...],
        key: str,
        *,
        refresh_ttl: bool | None = None,  # noqa: ARG002
    ) -> Item | None:
        """Retrieve a single item by exact ``node_id = f"{ns_path}/{key}"``."""
        node_id = _item_node_id(namespace, key)
        hits = self._client.memory_find(
            "",
            limit=20,
            node_id=node_id,
            scope=self._scope,
            agent_id=self._agent_id,
            **self._project_kw(),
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
        ttl: float | None = None,
    ) -> None:
        """Store an item via `artesian memory store` with unique ``node_id``.

        Uses ``node_id = f"{ns_path}/{key}"`` to prevent CAS collisions across
        keys sharing a namespace. Maps ``ttl`` (minutes, per LangGraph
        ``BaseStore`` contract) to RFC 3339 ``expires_at`` and always stamps
        RFC 3339 ``event_start``.
        """
        node_id = _item_node_id(namespace, key)
        now = _now_utc()
        kwargs: dict[str, Any] = {
            "node_id": node_id,
            "tags": [key],
            "scope": self._scope,
            "agent_id": self._agent_id,
            "event_start": _format_rfc3339(now),
            **self._project_kw(),
        }
        if ttl is not None:
            kwargs["expires_at"] = _format_rfc3339(now + timedelta(minutes=ttl))
        self._client.memory_store(_make_content(value), **kwargs)

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        """Delete an item by retracting (default) or forgetting its unique node_id."""
        node_id = _item_node_id(namespace, key)
        if self._hard_delete:
            self._client.memory_forget(
                node_id,
                reason="langgraph store delete",
                confirm=True,
            )
        else:
            self._client.memory_retract(
                node_id,
                reason="langgraph store delete",
                confirm=self._confirm_delete,
            )

    def search(  # type: ignore[override]
        self,
        namespace_prefix: tuple[str, ...],
        /,
        *,
        query: str | None = None,
        filter: dict[str, Any] | None = None,
        limit: int = 10,
        offset: int = 0,
        refresh_ttl: bool | None = None,  # noqa: ARG002
    ) -> list[SearchItem]:
        """Search memories via `artesian memory find`.

        When ``query`` is ``None``, issues a filter-only ``find("")`` query
        instead of ``"*"``. Prefix filtering is performed client-side because
        Artesian's ``--node-id`` flag performs exact matching.
        """
        find_query = "" if query is None else query
        needs_client_filter = bool(namespace_prefix) or bool(filter) or offset > 0
        fetch_limit = max((limit + offset) * 4, 64) if needs_client_filter else limit
        hits = self._client.memory_find(
            find_query,
            limit=fetch_limit,
            scope=self._scope,
            agent_id=self._agent_id,
            mmr=self._mmr,
            **self._project_kw(),
        )
        items: list[SearchItem] = []
        for hit in hits:
            node_id = str(hit.get("node_id", ""))
            if not _matches_namespace_prefix(node_id, namespace_prefix):
                continue
            item = _hit_to_search_item(hit, namespace_prefix)
            if not _matches_filter(item.value, filter):
                continue
            items.append(item)
        return items[offset : offset + limit]

    def list_namespaces(  # type: ignore[override]
        self,
        *,
        prefix: tuple[str, ...] | None = None,
        suffix: tuple[str, ...] | None = None,
        max_depth: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[tuple[str, ...]]:
        """Enumerate namespaces from stored item ``node_id`` paths."""
        hits = self._client.memory_find(
            "",
            limit=max(limit + offset, 1000),
            scope=self._scope,
            agent_id=self._agent_id,
            **self._project_kw(),
        )
        namespaces: set[tuple[str, ...]] = set()
        for hit in hits:
            parts = _node_id_to_parts(str(hit.get("node_id", "")))
            ns = parts[:-1] if len(parts) > 1 else ()
            if prefix is not None and ns[: len(prefix)] != prefix:
                continue
            if suffix is not None and (len(ns) < len(suffix) or ns[-len(suffix) :] != suffix):
                continue
            if max_depth is not None:
                ns = ns[:max_depth]
            namespaces.add(ns)
        ordered = sorted(namespaces)
        return ordered[offset : offset + limit]

    # ------------------------------------------------------------------
    # Async convenience methods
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
        if isinstance(op, PutOp):
            if op.value is None:
                self.delete(op.namespace, op.key)
            else:
                self.put(op.namespace, op.key, op.value, op.index, ttl=op.ttl)
            return None
        if isinstance(op, SearchOp):
            return self.search(
                op.namespace_prefix,
                query=op.query,
                filter=op.filter,
                limit=op.limit,
                offset=op.offset,
            )
        if isinstance(op, ListNamespacesOp):
            prefix_path: tuple[str, ...] | None = None
            suffix_path: tuple[str, ...] | None = None
            for condition in op.match_conditions or ():
                match_type = getattr(condition, "match_type", "prefix")
                if match_type == "prefix":
                    prefix_path = condition.path
                elif match_type == "suffix":
                    suffix_path = condition.path
            return self.list_namespaces(
                prefix=prefix_path,
                suffix=suffix_path,
                max_depth=op.max_depth,
                limit=op.limit,
                offset=op.offset,
            )
        raise ValueError(f"Unsupported operation type: {type(op)}")

    def __iter__(self) -> Iterator[Item]:  # type: ignore[override]
        raise NotImplementedError("ArtesianStore does not support iteration.")

    def __len__(self) -> int:
        raise NotImplementedError("ArtesianStore does not support len().")

    def _get_batch(self, ops: Sequence[Any]) -> list[Any]:  # type: ignore[override]
        return self.batch(ops)
