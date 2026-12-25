# SPDX-License-Identifier: Apache-2.0
"""ArtesianSaver: LangGraph BaseCheckpointSaver backed by governed Artesian sessions.

Checkpoints are persisted via governed `artesian session checkpoint` writes
using structured JSON entry payloads (`--request-id`, `--branch`,
`--expected-revision`, `--entry-id`, `--entry-content`) instead of hex-encoded
`--current-task` strings and regex recovery.

CLI commands used:
  - put()        -> `artesian session checkpoint --request-id ... --entry-content <json>`
  - get_tuple()  -> `artesian session resume <thread_id> --branch <branch>`
  - list()       -> `artesian session list --task <thread_id>`
  - put_writes() -> `artesian memory store <json>` with unique per-write node_id
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from artesian_langchain.client import ArtesianClient, ArtesianError

CHECKPOINT_SCHEMA = "artesian.langgraph.checkpoint.v2"
WRITE_SCHEMA = "artesian.langgraph.write.v2"


def _now_rfc3339() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _thread_id(config: RunnableConfig) -> str:
    """Extract thread_id from a LangGraph RunnableConfig."""
    configurable = config.get("configurable") or {}
    return str(configurable.get("thread_id", "default"))


def _checkpoint_id(config: RunnableConfig) -> str | None:
    """Extract checkpoint_id from a LangGraph RunnableConfig, if present."""
    configurable = config.get("configurable") or {}
    val = configurable.get("checkpoint_id")
    return str(val) if val is not None else None


def _make_config(thread_id: str, checkpoint_id: str | None = None) -> RunnableConfig:
    cfg: dict[str, Any] = {"thread_id": thread_id}
    if checkpoint_id is not None:
        cfg["checkpoint_id"] = checkpoint_id
    return RunnableConfig(configurable=cfg)


def _empty_checkpoint(checkpoint_id: str) -> Checkpoint:
    """Return a minimal valid Checkpoint TypedDict with a real UTC timestamp."""
    return Checkpoint(
        v=1,
        id=checkpoint_id,
        ts=_now_rfc3339(),
        channel_values={},
        channel_versions={},
        versions_seen={},
        updated_channels=None,
    )


def _empty_metadata() -> CheckpointMetadata:
    """Return a minimal valid CheckpointMetadata TypedDict."""
    return CheckpointMetadata(
        source="input",
        step=0,
        parents={},
        run_id="",
        counters_since_delta_snapshot={},
    )


class ArtesianSaver(BaseCheckpointSaver):  # type: ignore[type-arg]
    """LangGraph checkpointer backed by Artesian governed session handoff.

    Args:
        client: An ArtesianClient instance. Created with defaults if not provided.
        agent_id_prefix: Prefix prepended to thread_id when calling the CLI.
            Defaults to "langgraph".
        branch: Governed session branch name. Defaults to "main".
        user_id: Optional Artesian user identifier.
        project: Optional Artesian project scope passed as --project.
    """

    def __init__(
        self,
        client: ArtesianClient | None = None,
        *,
        agent_id_prefix: str = "langgraph",
        branch: str = "main",
        user_id: str | None = None,
        project: str | None = None,
    ) -> None:
        super().__init__(serde=JsonPlusSerializer())
        self._client = client or ArtesianClient()
        self._prefix = agent_id_prefix
        self._branch = branch
        self._user_id = user_id
        self._project = project
        self._latest_revisions: dict[str, str] = {}

    def _agent_id(self, thread_id: str) -> str:
        return f"{self._prefix}:{thread_id}"

    def _encode_checkpoint_envelope(
        self,
        thread_id: str,
        checkpoint_id: str,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
    ) -> str:
        """Encode a checkpoint + metadata pair into a clean JSON envelope.

        Uses plain JSON fields whenever both objects are JSON-native so governed
        session payloads remain directly inspectable, falling back to a typed
        base64 serde block for non-JSON objects (e.g. raw bytes).
        """
        envelope: dict[str, Any] = {
            "schema": CHECKPOINT_SCHEMA,
            "thread_id": thread_id,
            "checkpoint_id": checkpoint_id,
            "saved_at": _now_rfc3339(),
        }
        try:
            json.dumps((checkpoint, metadata), ensure_ascii=False, allow_nan=False)
            envelope["checkpoint"] = checkpoint
            envelope["metadata"] = metadata
            return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            serde: Any = self.serde
            type_str, payload_bytes = serde.dumps_typed((checkpoint, metadata))
            envelope["serde"] = {
                "encoding": "base64",
                "type": type_str,
                "data": base64.b64encode(payload_bytes).decode("ascii"),
            }
            return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))

    def _decode_checkpoint_envelope(
        self, envelope: dict[str, Any]
    ) -> tuple[Checkpoint, CheckpointMetadata]:
        """Decode a governed JSON checkpoint envelope back into (checkpoint, metadata)."""
        if "checkpoint" in envelope and "metadata" in envelope:
            return envelope["checkpoint"], envelope["metadata"]
        serde_info = envelope.get("serde")
        if isinstance(serde_info, dict):
            serde_type = str(serde_info.get("type", ""))
            encoding = serde_info.get("encoding", "")
            raw_data = serde_info.get("data")
            serde: Any = self.serde
            if encoding == "base64" and isinstance(raw_data, str):
                payload_bytes = base64.b64decode(raw_data.encode("ascii"))
                result = serde.loads_typed((serde_type, payload_bytes))
            elif encoding == "json":
                payload_bytes = json.dumps(raw_data).encode("utf-8")
                result = serde.loads_typed((serde_type, payload_bytes))
            else:
                raise ValueError(f"Unsupported checkpoint serde encoding: {encoding!r}")
            if isinstance(result, (tuple, list)) and len(result) == 2:
                return result[0], result[1]
            raise ValueError(f"Unexpected serde result shape: {type(result)}")
        raise ValueError("Missing checkpoint/metadata or serde block in envelope")

    # ------------------------------------------------------------------
    # Sync interface
    # ------------------------------------------------------------------

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],  # noqa: ARG002
    ) -> RunnableConfig:
        """Persist a checkpoint via governed `artesian session checkpoint`."""
        thread_id = _thread_id(config)
        checkpoint_id: str = checkpoint.get("id", "")
        entry_content = self._encode_checkpoint_envelope(
            thread_id, checkpoint_id, checkpoint, metadata
        )
        kwargs: dict[str, Any] = {
            "agent_id": self._agent_id(thread_id),
            "user_id": self._user_id,
            "session_id": thread_id,
            "task_id": checkpoint_id,
            "current_task": f"LangGraph checkpoint {checkpoint_id} for thread {thread_id}",
            "next_step": "resume",
            "request_id": f"lg-cp-{thread_id}-{checkpoint_id}",
            "branch": self._branch,
            "expected_revision": self._latest_revisions.get(thread_id),
            "entry_id": checkpoint_id or f"cp-{thread_id}",
            "entry_content": entry_content,
        }
        if self._project is not None:
            kwargs["project"] = self._project

        outcome = self._client.session_checkpoint(**kwargs)
        revision = outcome.get("revision")
        if isinstance(revision, str) and revision:
            self._latest_revisions[thread_id] = revision

        return _make_config(thread_id, checkpoint_id)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",  # noqa: ARG002
    ) -> None:
        """Persist pending writes as JSON records with unique per-write node_ids."""
        thread_id = _thread_id(config)
        checkpoint_id = _checkpoint_id(config) or ""
        serde: Any = self.serde

        for idx, (channel, value) in enumerate(writes):
            now_iso = _now_rfc3339()
            record: dict[str, Any] = {
                "schema": WRITE_SCHEMA,
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
                "task_id": task_id,
                "channel": channel,
                "saved_at": now_iso,
            }
            try:
                json.dumps(value, ensure_ascii=False, allow_nan=False)
                record["value"] = value
            except (TypeError, ValueError):
                type_str, payload_bytes = serde.dumps_typed(value)
                record["serde"] = {
                    "encoding": "base64",
                    "type": type_str,
                    "data": base64.b64encode(payload_bytes).decode("ascii"),
                }
            node_id = f"{self._prefix}-writes/{thread_id}/{checkpoint_id}/{task_id}/{idx}-{channel}"
            kwargs: dict[str, Any] = {
                "node_id": node_id,
                "tags": ["langgraph-write", f"thread:{thread_id}", f"checkpoint:{checkpoint_id}"],
                "scope": "agent",
                "agent_id": self._agent_id(thread_id),
                "session_id": thread_id,
                "task_id": checkpoint_id or None,
                "event_start": now_iso,
            }
            if self._project is not None:
                kwargs["project"] = self._project
            self._client.memory_store(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")),
                **kwargs,
            )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Retrieve the latest governed checkpoint tuple via `artesian session resume`."""
        thread_id = _thread_id(config)
        try:
            packet = self._client.session_resume(
                thread_id,
                user_id=self._user_id,
                branch=self._branch,
            )
        except ArtesianError:
            return None

        revision = packet.get("revision")
        if isinstance(revision, str) and revision:
            self._latest_revisions[thread_id] = revision

        return self._packet_to_tuple(packet, thread_id)

    def list(  # type: ignore[override]
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,  # noqa: ARG002
        before: RunnableConfig | None = None,  # noqa: ARG002
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List available checkpoint sessions via `artesian session list`."""
        thread_id = _thread_id(config) if config else None
        try:
            sessions = self._client.session_list(user_id=self._user_id, task_id=thread_id)
        except ArtesianError:
            return

        count = 0
        for session in sessions:
            key = session.get("key", {})
            tid = key.get("task_id", "")
            sid = key.get("session_id", "")
            if tid:
                yield CheckpointTuple(
                    config=_make_config(tid, sid),
                    checkpoint=_empty_checkpoint(sid),
                    metadata=_empty_metadata(),
                    parent_config=None,
                    pending_writes=[],
                )
                count += 1
                if limit is not None and count >= limit:
                    return

    # ------------------------------------------------------------------
    # Async interface
    # ------------------------------------------------------------------

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict[str, Any],
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        results = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for r in results:
            yield r

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_envelope(self, packet: dict[str, Any]) -> dict[str, Any] | None:
        """Locate and parse a governed JSON checkpoint envelope from a resume packet."""
        inner = packet.get("packet")
        sources: list[dict[str, Any]] = [packet]
        if isinstance(inner, dict):
            sources.append(inner)

        for src in sources:
            entry_content = src.get("entry_content")
            if isinstance(entry_content, dict) and entry_content.get("schema") == CHECKPOINT_SCHEMA:
                return entry_content
            if isinstance(entry_content, str):
                parsed = _try_parse_envelope(entry_content)
                if parsed is not None:
                    return parsed

            snapshot = src.get("snapshot")
            entries = snapshot.get("entries") if isinstance(snapshot, dict) else None
            if isinstance(entries, list):
                for entry in reversed(entries):
                    if not isinstance(entry, dict):
                        continue
                    parsed = _try_parse_envelope(entry.get("content"))
                    if parsed is not None:
                        return parsed

            state = src.get("restored_working_state")
            parsed = _try_parse_envelope(state)
            if parsed is not None:
                return parsed

        return None

    def _packet_to_tuple(self, packet: dict[str, Any], thread_id: str) -> CheckpointTuple:
        """Convert an Artesian resume packet to a LangGraph CheckpointTuple."""
        raw_inner = packet.get("packet")
        inner: dict[str, Any] = raw_inner if isinstance(raw_inner, dict) else packet
        raw_session = inner.get("session")
        session: dict[str, Any] = raw_session if isinstance(raw_session, dict) else {}
        session_id = str(session.get("session_id", ""))
        task_id = str(session.get("task_id", thread_id))

        envelope = self._extract_envelope(packet)
        if envelope is not None:
            try:
                checkpoint, metadata = self._decode_checkpoint_envelope(envelope)
                cp_id = str(envelope.get("checkpoint_id") or checkpoint.get("id") or session_id)
                return CheckpointTuple(
                    config=_make_config(task_id, cp_id),
                    checkpoint=checkpoint,
                    metadata=metadata,
                    parent_config=None,
                    pending_writes=[],
                )
            except Exception:
                pass

        return CheckpointTuple(
            config=_make_config(task_id, session_id),
            checkpoint=_empty_checkpoint(session_id),
            metadata=_empty_metadata(),
            parent_config=None,
            pending_writes=[],
        )


def _try_parse_envelope(raw: Any) -> dict[str, Any] | None:
    """Parse raw JSON string or dict if it matches CHECKPOINT_SCHEMA."""
    if isinstance(raw, dict):
        return raw if raw.get("schema") == CHECKPOINT_SCHEMA else None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text.startswith("{"):
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if isinstance(parsed, dict) and parsed.get("schema") == CHECKPOINT_SCHEMA:
        return parsed
    return None
