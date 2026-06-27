# SPDX-License-Identifier: Apache-2.0
"""ArtesianClient: subprocess transport wrapping the `artesian` CLI with JSON I/O.

The Artesian CLI is the robust, dependency-light transport for governed memory.
Every adapter in this package shells out via ArtesianClient so:
  - all recall/commit passes through Artesian's qualify-gate and OCF governance
  - no direct Qdrant / SQLite / file-store access is needed from Python
  - the binary path, config, and timeout are all configurable per instance

CLI output parsing notes (discovered from source inspection):
  - `memory find` → plain-text tab-separated lines: score\\tid\\tnode_id\\tcontent[\\tsource=...]
  - `memory store` → plain text: "stored memory id=<id> node_id=<node_id>"
  - `memory context` → plain text: index section + find hits
  - `memory answer` → JSON: {answer, extractive, sources}
  - `session checkpoint` → JSON: {key, updated_at, handed_off_from, entry_count, token_count}
  - `session resume` → JSON: resume packet (session, restored_working_state, snapshot, ...)
  - `session list` → JSON: list of session summaries
  - `handoff <session_id>` → JSON: same shape as session resume
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Any


class ArtesianError(Exception):
    """Raised when the artesian CLI exits non-zero or produces unparseable output."""

    def __init__(self, message: str, returncode: int = -1, stderr: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


@dataclass
class ArtesianClient:
    """Subprocess client for the `artesian` CLI.

    Args:
        binary: Path or name of the artesian binary. Defaults to "artesian".
        config: Optional path to artesian.toml config file. Passed as --config.
        root: Optional path to .artesian root dir. Passed as --root.
        backend: Optional backend override ("files", "sqlite-vec", "qdrant").
        cwd: Working directory for subprocesses. Defaults to os.getcwd().
        env: Extra environment variables merged into the subprocess environment.
        timeout: Subprocess timeout in seconds. Defaults to 30.
    """

    binary: str = "artesian"
    config: str | None = None
    root: str | None = None
    backend: str | None = None
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout: float = 30.0

    def _base_args(self) -> list[str]:
        """Build the common trailing flags shared by most subcommands."""
        args: list[str] = []
        if self.config:
            args += ["--config", self.config]
        if self.root:
            args += ["--root", self.root]
        if self.backend:
            args += ["--backend", self.backend]
        return args

    def _run(self, args: list[str], *, input_text: str | None = None) -> str:
        """Execute the artesian binary with the given argument list.

        Returns:
            The decoded stdout string.

        Raises:
            ArtesianError: If the process exits non-zero.
        """
        cmd = [self.binary] + args
        merged_env = {**os.environ, **self.env}
        try:
            result = subprocess.run(
                cmd,
                input=input_text,
                capture_output=True,
                text=True,
                cwd=self.cwd,
                env=merged_env,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise ArtesianError(
                f"artesian command timed out after {self.timeout}s: {shlex.join(cmd)}"
            ) from exc
        except FileNotFoundError as exc:
            raise ArtesianError(
                f"artesian binary not found: {self.binary!r}. "
                "Install Artesian from https://github.com/aquifer-labs/artesian"
            ) from exc

        if result.returncode != 0:
            raise ArtesianError(
                f"artesian exited {result.returncode}: {result.stderr.strip()}",
                returncode=result.returncode,
                stderr=result.stderr,
            )
        return result.stdout

    # ------------------------------------------------------------------
    # memory find  →  plain text, tab-separated
    # ------------------------------------------------------------------

    def memory_find(
        self,
        query: str,
        *,
        limit: int = 10,
        scope: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        user_id: str | None = None,
        node_id: str | None = None,
        mmr: bool = False,
        mmr_lambda: float | None = None,
        expand: bool = False,
        include_archived: bool = False,
    ) -> list[dict[str, Any]]:
        """Run `artesian memory find` and return parsed hit dicts.

        Each dict has keys: score (float), id (str), node_id (str), content (str),
        and optionally source (str), confidence (float).

        CLI output format (one line per hit):
            <score>\\t<id>\\t<node_id>\\t<content>[\\tsource=<s>][\\tconfidence=<c>]
        """
        args = ["memory", "find", query, "--limit", str(limit)]
        if scope:
            args += ["--scope", scope]
        if agent_id:
            args += ["--agent-id", agent_id]
        if session_id:
            args += ["--session-id", session_id]
        if task_id:
            args += ["--task-id", task_id]
        if user_id:
            args += ["--user-id", user_id]
        if node_id:
            args += ["--node-id", node_id]
        if mmr_lambda is not None:
            args += ["--mmr-lambda", str(mmr_lambda)]
        elif mmr:
            args.append("--mmr")
        if expand:
            args.append("--expand")
        if include_archived:
            args.append("--include-archived")
        args += self._base_args()

        raw = self._run(args)
        return _parse_find_output(raw)

    # ------------------------------------------------------------------
    # memory store  →  plain text "stored memory id=... node_id=..."
    # ------------------------------------------------------------------

    def memory_store(
        self,
        content: str,
        *,
        tags: list[str] | None = None,
        node_id: str | None = None,
        source: str | None = None,
        confidence: float | None = None,
        scope: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, str]:
        """Run `artesian memory store` and return {"id": ..., "node_id": ...}.

        CLI output: "stored memory id=<id> node_id=<node_id>"
        """
        args = ["memory", "store", content]
        for tag in tags or []:
            args += ["--tag", tag]
        if node_id:
            args += ["--node-id", node_id]
        if source:
            args += ["--source", source]
        if confidence is not None:
            args += ["--confidence", str(confidence)]
        if scope:
            args += ["--scope", scope]
        if agent_id:
            args += ["--agent-id", agent_id]
        if session_id:
            args += ["--session-id", session_id]
        if task_id:
            args += ["--task-id", task_id]
        if user_id:
            args += ["--user-id", user_id]
        args += self._base_args()

        raw = self._run(args).strip()
        return _parse_store_output(raw)

    # ------------------------------------------------------------------
    # memory answer  →  JSON {answer, extractive, sources}
    # ------------------------------------------------------------------

    def memory_answer(self, question: str, *, limit: int = 10) -> dict[str, Any]:
        """Run `artesian memory answer` and return the parsed JSON dict.

        Returns: {answer: str, extractive: bool, sources: list[str]}
        """
        args = ["memory", "answer", question, "--limit", str(limit)]
        args += self._base_args()
        raw = self._run(args)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            raise ArtesianError(f"Unexpected memory answer response type: {type(parsed)}\n{raw}")
        except json.JSONDecodeError as exc:
            raise ArtesianError(f"Failed to parse memory answer JSON: {exc}\n{raw}") from exc

    # ------------------------------------------------------------------
    # session checkpoint  →  JSON SessionSummary
    # ------------------------------------------------------------------

    def session_checkpoint(
        self,
        *,
        agent_id: str,
        user_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        current_task: str | None = None,
        next_step: str | None = None,
        decision: str | None = None,
        plan_pointer: str | None = None,
        last_failed_check: str | None = None,
    ) -> dict[str, Any]:
        """Run `artesian session checkpoint` and return JSON SessionSummary.

        Returns dict with: key {user_id, session_id, task_id}, updated_at,
        handed_off_from, entry_count, token_count.
        """
        args = ["session", "checkpoint", "--agent-id", agent_id]
        if user_id:
            args += ["--user", user_id]
        if session_id:
            args += ["--session", session_id]
        if task_id:
            args += ["--task", task_id]
        if current_task:
            args += ["--current-task", current_task]
        if next_step:
            args += ["--next-step", next_step]
        if decision:
            args += ["--decision", decision]
        if plan_pointer:
            args += ["--plan-pointer", plan_pointer]
        if last_failed_check:
            args += ["--last-failed-check", last_failed_check]
        args += self._base_args()

        raw = self._run(args)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            raise ArtesianError(f"Unexpected session checkpoint response: {type(parsed)}\n{raw}")
        except json.JSONDecodeError as exc:
            raise ArtesianError(f"Failed to parse session checkpoint JSON: {exc}\n{raw}") from exc

    # ------------------------------------------------------------------
    # session resume  →  JSON resume packet
    # ------------------------------------------------------------------

    def session_resume(
        self,
        task_query: str,
        *,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Run `artesian session resume` and return the full resume packet dict.

        Returns dict with: session, restored_working_state, goal, invariants,
        last_failed_check, sources, schema, snapshot.
        """
        args = ["session", "resume", task_query]
        if user_id:
            args += ["--user", user_id]
        args += self._base_args()

        raw = self._run(args)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            raise ArtesianError(f"Unexpected session resume response: {type(parsed)}\n{raw}")
        except json.JSONDecodeError as exc:
            raise ArtesianError(f"Failed to parse session resume JSON: {exc}\n{raw}") from exc

    # ------------------------------------------------------------------
    # session list  →  JSON list[SessionSummary]
    # ------------------------------------------------------------------

    def session_list(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run `artesian session list` and return list of SessionSummary dicts."""
        args = ["session", "list"]
        if user_id:
            args += ["--user", user_id]
        if session_id:
            args += ["--session", session_id]
        if task_id:
            args += ["--task", task_id]
        args += self._base_args()

        raw = self._run(args)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
            raise ArtesianError(f"Unexpected session list response: {type(parsed)}\n{raw}")
        except json.JSONDecodeError as exc:
            raise ArtesianError(f"Failed to parse session list JSON: {exc}\n{raw}") from exc

    # ------------------------------------------------------------------
    # handoff  →  JSON resume packet (same shape as session resume)
    # ------------------------------------------------------------------

    def handoff(
        self,
        session_id: str,
        *,
        user_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Run `artesian handoff <session_id>` and return the resume packet dict."""
        args = ["handoff", session_id]
        if user_id:
            args += ["--user", user_id]
        if task_id:
            args += ["--task", task_id]
        args += self._base_args()

        raw = self._run(args)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            raise ArtesianError(f"Unexpected handoff response: {type(parsed)}\n{raw}")
        except json.JSONDecodeError as exc:
            raise ArtesianError(f"Failed to parse handoff JSON: {exc}\n{raw}") from exc


# ---------------------------------------------------------------------------
# Output parsers for plain-text CLI formats
# ---------------------------------------------------------------------------


def _parse_find_output(raw: str) -> list[dict[str, Any]]:
    """Parse `artesian memory find` tab-separated output into a list of hit dicts.

    Line format:
        <score>\\t<id>\\t<node_id>\\t<content>[\\tsource=<s>][\\tconfidence=<c>]
    """
    hits: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 4:  # noqa: PLR2004
            continue
        hit: dict[str, Any] = {
            "score": _safe_float(parts[0]),
            "id": parts[1],
            "node_id": parts[2],
            "content": parts[3],
        }
        for extra in parts[4:]:
            if extra.startswith("source="):
                hit["source"] = extra[len("source=") :]
            elif extra.startswith("confidence="):
                hit["confidence"] = _safe_float(extra[len("confidence=") :])
        hits.append(hit)
    return hits


def _parse_store_output(raw: str) -> dict[str, str]:
    """Parse `artesian memory store` plain-text output.

    Expected: "stored memory id=<id> node_id=<node_id>"
    Returns: {"id": ..., "node_id": ...}
    """
    parts = raw.split()
    result: dict[str, str] = {"id": "", "node_id": ""}
    for part in parts:
        if part.startswith("id="):
            result["id"] = part[3:]
        elif part.startswith("node_id="):
            result["node_id"] = part[8:]
    return result


def _safe_float(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return 0.0
