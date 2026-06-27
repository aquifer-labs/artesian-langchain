# SPDX-License-Identifier: Apache-2.0
"""ArtesianSaver: LangGraph BaseCheckpointSaver backed by Artesian OCF session handoff.

Thread/checkpoint state is stored via Artesian's session checkpoint mechanism,
which uses the Open Checkpoint Format (OCF) for cross-agent session handoff.
This means a checkpoint written by one agent (e.g. LangGraph) can be resumed
by any other agent that uses Artesian — enabling governed multi-agent handoff.

CLI commands used:
  - put()       → `artesian session checkpoint --agent-id <thread_id> ...`
  - get_tuple() → `artesian session resume <thread_id>` (fuzzy task query)
  - list()      → `artesian session list --task <thread_id>`
  - put_writes() → stored as memory records tagged with checkpoint metadata
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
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
    """Return a minimal valid Checkpoint TypedDict."""
    return Checkpoint(
        v=1,
        id=checkpoint_id,
        ts="1970-01-01T00:00:00+00:00",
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
    """LangGraph checkpointer backed by Artesian OCF session handoff.

    Checkpoints are stored as Artesian session records using
    `artesian session checkpoint`. This enables cross-agent session continuity:
    a checkpoint written here can be read and resumed by any other agent
    (Codex, Claude, custom) that uses Artesian's resume/handoff mechanism.

    Args:
        client: An ArtesianClient instance. Created with defaults if not provided.
        agent_id_prefix: Prefix prepended to thread_id when calling the CLI, to
            namespace checkpoints by application. Defaults to "langgraph".
    """

    def __init__(
        self,
        client: ArtesianClient | None = None,
        *,
        agent_id_prefix: str = "langgraph",
    ) -> None:
        super().__init__(serde=JsonPlusSerializer())
        self._client = client or ArtesianClient()
        self._prefix = agent_id_prefix

    def _agent_id(self, thread_id: str) -> str:
        return f"{self._prefix}:{thread_id}"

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
        """Persist a checkpoint via `artesian session checkpoint`.

        Serializes the checkpoint + metadata with JsonPlusSerializer and stores
        the JSON blob as the current_task field so it can be recovered on resume.
        """
        thread_id = _thread_id(config)
        checkpoint_id: str = checkpoint.get("id", "")

        # Serialize to a compact blob using LangGraph's own serde
        serde: Any = self.serde
        blob = serde.dumps_typed((checkpoint, metadata))
        type_str, payload_bytes = blob
        payload_str = payload_bytes.hex()
        task_description = f"checkpoint:{checkpoint_id}:type:{type_str}:payload:{payload_str}"

        self._client.session_checkpoint(
            agent_id=self._agent_id(thread_id),
            task_id=checkpoint_id,
            current_task=task_description,
            next_step="resume",
        )

        return _make_config(thread_id, checkpoint_id)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",  # noqa: ARG002
    ) -> None:
        """Persist pending writes via `artesian memory store`.

        Writes are stored as tagged memory records associated with the checkpoint
        thread, so they can be retrieved on the next resume cycle.
        """
        thread_id = _thread_id(config)
        checkpoint_id = _checkpoint_id(config) or ""

        serde: Any = self.serde
        for channel, value in writes:
            type_str, payload_bytes = serde.dumps_typed(value)
            content = (
                f"write:channel={channel}:task_id={task_id}"
                f":checkpoint_id={checkpoint_id}"
                f":type={type_str}:payload={payload_bytes.hex()}"
            )
            self._client.memory_store(
                content,
                tags=["langgraph-write", f"thread:{thread_id}", f"checkpoint:{checkpoint_id}"],
                scope="agent",
                agent_id=self._agent_id(thread_id),
            )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Retrieve the latest checkpoint tuple via `artesian session resume`.

        Uses the thread_id as the fuzzy task query to find the most-recent session.
        Returns None if no session exists yet.
        """
        thread_id = _thread_id(config)
        try:
            packet = self._client.session_resume(thread_id, user_id=None)
        except ArtesianError:
            return None

        return self._packet_to_tuple(packet, thread_id)

    def list(  # type: ignore[override]
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,  # noqa: ARG002
        before: RunnableConfig | None = None,  # noqa: ARG002
        limit: int | None = None,  # noqa: ARG002
    ) -> Iterator[CheckpointTuple]:
        """List available checkpoint sessions via `artesian session list`."""
        thread_id = _thread_id(config) if config else None
        try:
            sessions = self._client.session_list(task_id=thread_id)
        except ArtesianError:
            return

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

    def _packet_to_tuple(self, packet: dict[str, Any], thread_id: str) -> CheckpointTuple:
        """Convert an Artesian resume packet to a LangGraph CheckpointTuple."""
        session = packet.get("session", {})
        session_id = session.get("session_id", "")
        task_id = session.get("task_id", thread_id)

        raw_state: str = packet.get("restored_working_state", "")

        checkpoint: Checkpoint
        metadata: CheckpointMetadata

        if "checkpoint:" in raw_state:
            try:
                checkpoint, metadata = self._decode_payload(raw_state)
            except Exception:
                checkpoint = _empty_checkpoint(session_id)
                metadata = _empty_metadata()
        else:
            checkpoint = _empty_checkpoint(session_id)
            metadata = _empty_metadata()

        return CheckpointTuple(
            config=_make_config(task_id, session_id),
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=None,
            pending_writes=[],
        )

    def _decode_payload(self, raw_state: str) -> tuple[Checkpoint, CheckpointMetadata]:
        """Decode a serialized checkpoint blob from the stored task description."""
        import re

        pattern = (
            r"checkpoint:(?P<cid>[^:]+)"
            r":type:(?P<type>[^:]+)"
            r":payload:(?P<payload>[0-9a-f]+)"
        )
        m = re.search(pattern, raw_state)
        if not m:
            raise ValueError("No decodable checkpoint payload found in working state")

        type_str = m.group("type")
        payload_bytes = bytes.fromhex(m.group("payload"))
        serde: Any = self.serde
        result = serde.loads_typed((type_str, payload_bytes))
        if isinstance(result, (tuple, list)) and len(result) == 2:  # noqa: PLR2004
            chk, meta = result[0], result[1]
            return chk, meta
        raise ValueError(f"Unexpected serde result shape: {type(result)}")
