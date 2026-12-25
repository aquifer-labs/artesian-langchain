# SPDX-License-Identifier: Apache-2.0
"""Minimal LangGraph context-engineering middleware (Write/Select/Compress/Isolate).

Provides a thin, dependency-light layer over `ArtesianStore`:
  - **Write:** Persist working/extracted context dicts with explicit namespace
    and optional TTL mapped to RFC 3339 `expires_at`.
  - **Select:** Recall relevant governed items via `ArtesianStore.search()`
    (filter-only when `query=None`, MMR optional).
  - **Compress:** Deterministically deduplicate and pack recalled items inside
    a token budget before injecting into prompts.
  - **Isolate:** Derive a child middleware scoped to a dedicated subagent
    namespace and `agent_id` to prevent cross-agent state leakage.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.store.base import SearchItem

from artesian_langchain.client import ArtesianClient
from artesian_langchain.store import ArtesianStore


@dataclass(frozen=True)
class ContextMiddlewareConfig:
    """Configuration for `ArtesianContextMiddleware`."""

    namespace: tuple[str, ...] = ("context",)
    scope: str = "session"
    agent_id: str | None = None
    project: str | None = None
    select_limit: int = 8
    max_tokens: int = 1200
    isolate_prefix: str = "subagent"
    mmr: bool = True


@dataclass(frozen=True)
class CompressedContext:
    """Result of packing recalled context items into a token budget."""

    text: str
    items_kept: int
    items_dropped: int
    estimated_tokens: int


def _estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token heuristic for budget packing."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _render_entry(entry: SearchItem | str | dict[str, Any]) -> str:
    """Render a context entry into a single compact text line."""
    if isinstance(entry, SearchItem):
        body = entry.value.get("text") if len(entry.value) == 1 and "text" in entry.value else None
        if isinstance(body, str):
            return f"[{entry.key}] {body}"
        return f"[{entry.key}] {json.dumps(entry.value, ensure_ascii=False, sort_keys=True)}"
    if isinstance(entry, dict):
        return json.dumps(entry, ensure_ascii=False, sort_keys=True)
    return str(entry)


class ArtesianContextMiddleware:
    """Minimal LangGraph Write / Select / Compress / Isolate middleware.

    Args:
        store: Optional preconfigured `ArtesianStore`. Constructed from
            `client` and `config` when omitted.
        client: Optional `ArtesianClient` used when constructing a default store.
        config: Middleware configuration. Defaults to `ContextMiddlewareConfig()`.
    """

    def __init__(
        self,
        store: ArtesianStore | None = None,
        *,
        client: ArtesianClient | None = None,
        config: ContextMiddlewareConfig | None = None,
    ) -> None:
        self._config = config or ContextMiddlewareConfig()
        self._store = (
            store
            if store is not None
            else ArtesianStore(
                client=client,
                default_scope=self._config.scope,
                agent_id=self._config.agent_id,
                project=self._config.project,
                mmr=self._config.mmr,
            )
        )

    @property
    def config(self) -> ContextMiddlewareConfig:
        return self._config

    @property
    def store(self) -> ArtesianStore:
        return self._store

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def write(
        self,
        value: dict[str, Any],
        *,
        key: str | None = None,
        namespace: tuple[str, ...] | None = None,
        ttl: float | None = None,
    ) -> str:
        """Persist a context dict into the configured namespace and return its key."""
        item_key = key or f"ctx-{uuid.uuid4().hex[:12]}"
        ns = namespace if namespace is not None else self._config.namespace
        self._store.put(ns, item_key, value, ttl=ttl)
        return item_key

    async def awrite(
        self,
        value: dict[str, Any],
        *,
        key: str | None = None,
        namespace: tuple[str, ...] | None = None,
        ttl: float | None = None,
    ) -> str:
        return await asyncio.to_thread(self.write, value, key=key, namespace=namespace, ttl=ttl)

    # ------------------------------------------------------------------
    # Select
    # ------------------------------------------------------------------

    def select(
        self,
        query: str | None = None,
        *,
        namespace: tuple[str, ...] | None = None,
        limit: int | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchItem]:
        """Recall relevant context items from the configured namespace."""
        ns = namespace if namespace is not None else self._config.namespace
        eff_limit = self._config.select_limit if limit is None else limit
        return self._store.search(ns, query=query, filter=filter, limit=eff_limit)

    async def aselect(
        self,
        query: str | None = None,
        *,
        namespace: tuple[str, ...] | None = None,
        limit: int | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[SearchItem]:
        return await asyncio.to_thread(
            self.select, query, namespace=namespace, limit=limit, filter=filter
        )

    # ------------------------------------------------------------------
    # Compress
    # ------------------------------------------------------------------

    def compress(
        self,
        items: Sequence[SearchItem | str | dict[str, Any]],
        *,
        max_tokens: int | None = None,
    ) -> CompressedContext:
        """Deduplicate and pack entries inside the configured token budget."""
        budget = self._config.max_tokens if max_tokens is None else max_tokens
        seen: set[str] = set()
        kept_lines: list[str] = []
        dropped = 0
        used_tokens = 0

        for item in items:
            line = _render_entry(item).strip()
            if not line:
                dropped += 1
                continue
            normalized = " ".join(line.lower().split())
            if normalized in seen:
                dropped += 1
                continue
            line_tokens = _estimate_tokens(line)
            if used_tokens + line_tokens > budget:
                dropped += 1
                continue
            seen.add(normalized)
            kept_lines.append(line)
            used_tokens += line_tokens

        return CompressedContext(
            text="\n".join(kept_lines),
            items_kept=len(kept_lines),
            items_dropped=dropped,
            estimated_tokens=used_tokens,
        )

    # ------------------------------------------------------------------
    # Isolate
    # ------------------------------------------------------------------

    def isolate(
        self,
        subagent_id: str,
        *,
        base_namespace: tuple[str, ...] | None = None,
    ) -> ArtesianContextMiddleware:
        """Return a child middleware isolated to a subagent-specific namespace."""
        base = base_namespace if base_namespace is not None else self._config.namespace
        child_config = ContextMiddlewareConfig(
            namespace=(*base, self._config.isolate_prefix, subagent_id),
            scope=self._config.scope,
            agent_id=subagent_id,
            project=self._config.project,
            select_limit=self._config.select_limit,
            max_tokens=self._config.max_tokens,
            isolate_prefix=self._config.isolate_prefix,
            mmr=self._config.mmr,
        )
        return ArtesianContextMiddleware(
            store=ArtesianStore(
                client=self._store._client,
                default_scope=child_config.scope,
                agent_id=child_config.agent_id,
                project=child_config.project,
                mmr=child_config.mmr,
            ),
            config=child_config,
        )

    # ------------------------------------------------------------------
    # LangGraph node helper
    # ------------------------------------------------------------------

    def as_node(
        self,
        *,
        query_key: str = "query",
        output_key: str = "context",
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """Build a minimal LangGraph-compatible node running select -> compress."""

        def _node(state: dict[str, Any]) -> dict[str, Any]:
            raw_query = state.get(query_key)
            query = str(raw_query) if raw_query is not None else None
            selected = self.select(query)
            compressed = self.compress(selected)
            return {
                output_key: compressed.text,
                f"{output_key}_meta": {
                    "items_kept": compressed.items_kept,
                    "items_dropped": compressed.items_dropped,
                    "estimated_tokens": compressed.estimated_tokens,
                    "namespace": list(self._config.namespace),
                    "agent_id": self._config.agent_id,
                },
            }

        return _node
