# SPDX-License-Identifier: Apache-2.0
"""artesian-langchain: LangChain + LangGraph adapters for Artesian governed agent memory.

Routes LangChain/LangGraph memory, checkpoints, chat history, and context
middleware through the `artesian` CLI: canonical storage with tag schema,
degraded-text policy, and provenance stamping; working-session qualification for
session-scoped writes and governed checkpoints; hybrid MMR retrieval; and OCF
cross-agent session handoff.
"""

from artesian_langchain.checkpoint import ArtesianSaver
from artesian_langchain.client import ArtesianClient, ArtesianError
from artesian_langchain.history import ArtesianChatMessageHistory
from artesian_langchain.middleware import (
    ArtesianContextMiddleware,
    CompressedContext,
    ContextMiddlewareConfig,
)
from artesian_langchain.store import ArtesianStore

__all__ = [
    "ArtesianClient",
    "ArtesianError",
    "ArtesianStore",
    "ArtesianSaver",
    "ArtesianChatMessageHistory",
    "ArtesianContextMiddleware",
    "CompressedContext",
    "ContextMiddlewareConfig",
]

__version__ = "0.2.0"
