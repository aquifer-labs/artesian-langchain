# SPDX-License-Identifier: Apache-2.0
"""ArtesianClient: subprocess transport wrapping the `artesian` CLI.

The Artesian CLI is the dependency-light transport for governed memory.
Every adapter in this package shells out via ArtesianClient so:
  - writes pass through Artesian's canonical storage, tag schema, degraded-text
    policy, and provenance stamping (plus working-session qualification for
    `scope="session"` and governed checkpoints)
  - no direct Qdrant / SQLite / file-store access is needed from Python
  - binary path, config, root, project, backend, and timeout are configurable

CLI output parsing notes:
  - `memory find` -> JSON (when emitted) or tab-separated plain text:
      `<score>\\t<id>\\t<node_id>\\t<content>[\\tkey=value...]`
      (leading `# scope_applied` header and JSON scope line are ignored)
  - `memory store` -> JSON (when emitted) or plain text:
      `"stored memory id=<id> node_id=<node_id>"`
  - `memory retract` -> JSON or `"retracted node_id=<id> state=<s> supersede_node_id=<sid>"`
  - `memory forget` -> JSON or `"forgot node_id=<id> deleted_points=<n> ..."`
  - `memory answer` -> JSON: `{answer, extractive, sources}`
  - `memory tags` -> JSON: `{tags, scope_applied}`
  - `session checkpoint` -> JSON: SessionSummary or governed checkpoint outcome
  - `session resume` -> JSON: resume packet
  - `session list` -> JSON: list of session summaries
  - `session lifecycle` -> JSON: lifecycle transition outcome
  - `handoff <session_id>` -> JSON: resume packet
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
        backend: Optional backend override ("files", "sqlite-vec", "qdrant", "okf").
        project: Optional default Artesian project scope passed as --project.
        cwd: Working directory for subprocesses. Defaults to os.getcwd().
        env: Extra environment variables merged into the subprocess environment.
        timeout: Subprocess timeout in seconds. Defaults to 30.
    """

    binary: str = "artesian"
    config: str | None = None
    root: str | None = None
    backend: str | None = None
    project: str | None = None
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

    def _effective_project(self, project: str | None) -> str | None:
        return project if project is not None else self.project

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

    def _parse_json_dict(self, raw: str, context: str) -> dict[str, Any]:
        """Parse a JSON object response from the CLI."""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ArtesianError(f"Failed to parse {context} JSON: {exc}\n{raw}") from exc
        if isinstance(parsed, dict):
            return parsed
        raise ArtesianError(f"Unexpected {context} response type: {type(parsed)}\n{raw}")

    # ------------------------------------------------------------------
    # memory find  ->  JSON or plain text, tab-separated
    # ------------------------------------------------------------------

    def memory_find(
        self,
        query: str = "",
        *,
        limit: int = 10,
        scope: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        user_id: str | None = None,
        project: str | None = None,
        node_id: str | None = None,
        tags_all: list[str] | None = None,
        tags_any: list[str] | None = None,
        record_kind: str | None = None,
        okf_type: str | None = None,
        state_key: str | None = None,
        infer_mode: str | None = None,
        evidence_ref: str | None = None,
        expires_at: str | None = None,
        event_start: str | None = None,
        supersedes_id: str | None = None,
        mmr: bool = False,
        mmr_lambda: float | None = None,
        expand: bool = False,
        include_archived: bool = False,
        include_retracted: bool = False,
        no_track_access: bool = False,
        as_json: bool = False,
    ) -> list[dict[str, Any]]:
        """Run `artesian memory find` and return parsed hit dicts.

        Supports filter-only queries by passing ``query=""``.
        Handles both JSON output and legacy tab-separated plain text.
        """
        args = ["memory", "find", query, "--limit", str(limit)]
        for tag in tags_all or []:
            args += ["--tag", tag]
        for tag in tags_any or []:
            args += ["--any-tag", tag]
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
        eff_project = self._effective_project(project)
        if eff_project:
            args += ["--project", eff_project]
        if node_id:
            args += ["--node-id", node_id]
        if record_kind:
            args += ["--record-kind", record_kind]
        if okf_type:
            args += ["--okf-type", okf_type]
        if state_key:
            args += ["--state-key", state_key]
        if infer_mode:
            args += ["--infer-mode", infer_mode]
        if evidence_ref:
            args += ["--evidence-ref", evidence_ref]
        if expires_at:
            args += ["--expires-at", expires_at]
        if event_start:
            args += ["--event-start", event_start]
        if supersedes_id:
            args += ["--supersedes-id", supersedes_id]
        if mmr_lambda is not None:
            args += ["--mmr-lambda", str(mmr_lambda)]
        elif mmr:
            args.append("--mmr")
        if expand:
            args.append("--expand")
        if include_archived:
            args.append("--include-archived")
        if include_retracted:
            args.append("--include-retracted")
        if no_track_access:
            args.append("--no-track-access")
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args)
        return _parse_find_output(raw)

    # ------------------------------------------------------------------
    # memory store  ->  JSON or plain text "stored memory id=... node_id=..."
    # ------------------------------------------------------------------

    def memory_store(
        self,
        content: str,
        *,
        tags: list[str] | None = None,
        node_id: str | None = None,
        title: str | None = None,
        source: str | None = None,
        author_id: str | None = None,
        confidence: float | None = None,
        scope: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        user_id: str | None = None,
        project: str | None = None,
        record_kind: str | None = None,
        okf_type: str | None = None,
        state_key: str | None = None,
        infer_mode: str | None = None,
        evidence_ref: str | None = None,
        expires_at: str | None = None,
        event_start: str | None = None,
        supersedes_id: str | None = None,
        as_json: bool = False,
    ) -> dict[str, Any]:
        """Run `artesian memory store` and return parsed receipt dict.

        Always contains ``id`` and ``node_id`` keys; preserves extra fields when
        the CLI emits JSON.
        """
        args = ["memory", "store", content]
        for tag in tags or []:
            args += ["--tag", tag]
        if node_id:
            args += ["--node-id", node_id]
        if title:
            args += ["--title", title]
        if source:
            args += ["--source", source]
        if author_id:
            args += ["--author", author_id]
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
        eff_project = self._effective_project(project)
        if eff_project:
            args += ["--project", eff_project]
        if record_kind:
            args += ["--record-kind", record_kind]
        if okf_type:
            args += ["--okf-type", okf_type]
        if state_key:
            args += ["--state-key", state_key]
        if infer_mode:
            args += ["--infer-mode", infer_mode]
        if evidence_ref:
            args += ["--evidence-ref", evidence_ref]
        if expires_at:
            args += ["--expires-at", expires_at]
        if event_start:
            args += ["--event-start", event_start]
        if supersedes_id:
            args += ["--supersedes-id", supersedes_id]
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args).strip()
        return _parse_store_output(raw)

    # ------------------------------------------------------------------
    # memory retract / forget / tags
    # ------------------------------------------------------------------

    def memory_retract(
        self,
        node_id: str,
        *,
        reason: str | None = None,
        superseded_by: str | None = None,
        confirm: bool = False,
        as_json: bool = False,
    ) -> dict[str, Any]:
        """Run `artesian memory retract <node_id>` (soft, auditable removal)."""
        args = ["memory", "retract", node_id]
        if reason:
            args += ["--reason", reason]
        if superseded_by:
            args += ["--superseded-by", superseded_by]
        if confirm:
            args.append("--confirm")
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args).strip()
        return _parse_kv_or_json(raw)

    def memory_forget(
        self,
        node_id: str,
        *,
        reason: str,
        confirm: bool = False,
        as_json: bool = False,
    ) -> dict[str, Any]:
        """Run `artesian memory forget <node_id> --reason <reason>` (hard delete)."""
        args = ["memory", "forget", node_id, "--reason", reason]
        if confirm:
            args.append("--confirm")
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args).strip()
        return _parse_kv_or_json(raw)

    def memory_tags(
        self,
        *,
        project: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Run `artesian memory tags` and return the parsed JSON dict."""
        args = ["memory", "tags"]
        eff_project = self._effective_project(project)
        if eff_project:
            args += ["--project", eff_project]
        if user_id:
            args += ["--user-id", user_id]
        args += self._base_args()

        raw = self._run(args)
        return self._parse_json_dict(raw, "memory tags")

    # ------------------------------------------------------------------
    # memory answer  ->  JSON {answer, extractive, sources}
    # ------------------------------------------------------------------

    def memory_answer(self, question: str, *, limit: int = 10) -> dict[str, Any]:
        """Run `artesian memory answer` and return the parsed JSON dict.

        Returns: {answer: str, extractive: bool, sources: list[str]}
        """
        args = ["memory", "answer", question, "--limit", str(limit)]
        args += self._base_args()
        raw = self._run(args)
        return self._parse_json_dict(raw, "memory answer")

    # ------------------------------------------------------------------
    # session checkpoint  ->  JSON SessionSummary or governed outcome
    # ------------------------------------------------------------------

    def session_checkpoint(
        self,
        *,
        agent_id: str,
        project: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        current_task: str | None = None,
        next_step: str | None = None,
        decision: str | None = None,
        plan_pointer: str | None = None,
        last_failed_check: str | None = None,
        request_id: str | None = None,
        branch: str | None = None,
        expected_revision: str | None = None,
        max_tokens: int | None = None,
        entry_id: str | None = None,
        entry_content: str | None = None,
        as_json: bool = False,
    ) -> dict[str, Any]:
        """Run `artesian session checkpoint` and return parsed JSON dict.

        When ``request_id`` is provided, writes a governed working-session
        checkpoint (optionally including ``branch``, ``expected_revision``,
        ``entry_id``, and ``entry_content``).
        """
        args = ["session", "checkpoint", "--agent-id", agent_id]
        eff_project = self._effective_project(project)
        if eff_project:
            args += ["--project", eff_project]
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
        if request_id:
            args += ["--request-id", request_id]
        if branch:
            args += ["--branch", branch]
        if expected_revision:
            args += ["--expected-revision", expected_revision]
        if max_tokens is not None:
            args += ["--max-tokens", str(max_tokens)]
        if entry_id:
            args += ["--entry-id", entry_id]
        if entry_content is not None:
            args += ["--entry-content", entry_content]
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args)
        return self._parse_json_dict(raw, "session checkpoint")

    # ------------------------------------------------------------------
    # session resume  ->  JSON resume packet
    # ------------------------------------------------------------------

    def session_resume(
        self,
        task_query: str,
        *,
        user_id: str | None = None,
        branch: str | None = None,
        as_json: bool = False,
    ) -> dict[str, Any]:
        """Run `artesian session resume` and return the resume packet dict."""
        args = ["session", "resume", task_query]
        if user_id:
            args += ["--user", user_id]
        if branch:
            args += ["--branch", branch]
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args)
        return self._parse_json_dict(raw, "session resume")

    # ------------------------------------------------------------------
    # session lifecycle  ->  JSON lifecycle outcome
    # ------------------------------------------------------------------

    def session_lifecycle(
        self,
        action: str,
        *,
        session_id: str,
        branch: str,
        request_id: str,
        expected_revision: str,
        user_id: str | None = None,
        task_id: str | None = None,
        archive_after_seconds: int | None = None,
        as_json: bool = False,
    ) -> dict[str, Any]:
        """Run `artesian session lifecycle <close|archive|restore>`."""
        args = [
            "session",
            "lifecycle",
            action,
            "--session",
            session_id,
            "--branch",
            branch,
            "--request-id",
            request_id,
            "--expected-revision",
            expected_revision,
        ]
        if user_id:
            args += ["--user", user_id]
        if task_id:
            args += ["--task", task_id]
        if archive_after_seconds is not None:
            args += ["--archive-after-seconds", str(archive_after_seconds)]
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args)
        return self._parse_json_dict(raw, f"session lifecycle {action}")

    # ------------------------------------------------------------------
    # session list  ->  JSON list[SessionSummary]
    # ------------------------------------------------------------------

    def session_list(
        self,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        task_id: str | None = None,
        as_json: bool = False,
    ) -> list[dict[str, Any]]:
        """Run `artesian session list` and return list of SessionSummary dicts."""
        args = ["session", "list"]
        if user_id:
            args += ["--user", user_id]
        if session_id:
            args += ["--session", session_id]
        if task_id:
            args += ["--task", task_id]
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ArtesianError(f"Failed to parse session list JSON: {exc}\n{raw}") from exc
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        raise ArtesianError(f"Unexpected session list response: {type(parsed)}\n{raw}")

    # ------------------------------------------------------------------
    # handoff  ->  JSON resume packet (same shape as session resume)
    # ------------------------------------------------------------------

    def handoff(
        self,
        session_id: str,
        *,
        user_id: str | None = None,
        task_id: str | None = None,
        as_json: bool = False,
    ) -> dict[str, Any]:
        """Run `artesian handoff <session_id>` and return the resume packet dict."""
        args = ["handoff", session_id]
        if user_id:
            args += ["--user", user_id]
        if task_id:
            args += ["--task", task_id]
        if as_json:
            args.append("--json")
        args += self._base_args()

        raw = self._run(args)
        return self._parse_json_dict(raw, "handoff")


# ---------------------------------------------------------------------------
# Output parsers for JSON and plain-text CLI formats
# ---------------------------------------------------------------------------


_FLOAT_EXTRA_KEYS = frozenset({"confidence"})
_INT_EXTRA_KEYS = frozenset({"useful_count", "session_distance"})
_JSON_EXTRA_KEYS = frozenset({"okf", "metadata"})


def _parse_find_output(raw: str) -> list[dict[str, Any]]:
    """Parse `artesian memory find` output (JSON or tab-separated plain text).

    Plain-text line format:
        <score>\\t<id>\\t<node_id>\\t<content>[\\t<key>=<value>...]
    Leading `# scope_applied` headers and standalone JSON scope lines are skipped.
    """
    stripped = raw.strip()
    if not stripped:
        return []

    if stripped[0] in "[{":
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
        if isinstance(parsed, dict):
            for key in ("hits", "results", "items"):
                candidate = parsed.get(key)
                if isinstance(candidate, list):
                    return [item for item in candidate if isinstance(item, dict)]

    hits: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or (line.startswith("{") and "\t" not in line):
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        hit: dict[str, Any] = {
            "score": _safe_float(parts[0]),
            "id": parts[1],
            "node_id": parts[2],
            "content": parts[3],
        }
        for extra in parts[4:]:
            if "=" not in extra:
                continue
            k, v = extra.split("=", 1)
            if k in _FLOAT_EXTRA_KEYS:
                hit[k] = _safe_float(v)
            elif k in _INT_EXTRA_KEYS:
                hit[k] = _safe_int(v)
            elif k in _JSON_EXTRA_KEYS:
                try:
                    hit[k] = json.loads(v)
                except (json.JSONDecodeError, ValueError):
                    hit[k] = v
            else:
                hit[k] = v
        hits.append(hit)
    return hits


def _parse_store_output(raw: str) -> dict[str, Any]:
    """Parse `artesian memory store` output (JSON or plain-text key=value).

    Plain-text format: "stored memory id=<id> node_id=<node_id>"
    Always returns a dict containing at least ``id`` and ``node_id``.
    """
    stripped = raw.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            result: dict[str, Any] = dict(parsed)
            result.setdefault("id", "")
            result.setdefault("node_id", "")
            return result

    parsed_kv = _parse_kv_tokens(stripped)
    return {
        "id": parsed_kv.get("id", ""),
        "node_id": parsed_kv.get("node_id", ""),
    }


def _parse_kv_or_json(raw: str) -> dict[str, Any]:
    """Parse a JSON object response, falling back to whitespace key=value tokens."""
    stripped = raw.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    return _parse_kv_tokens(stripped)


def _parse_kv_tokens(raw: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in raw.split():
        if "=" in part:
            k, v = part.split("=", 1)
            result[k] = v
    return result


def _safe_float(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return 0.0


def _safe_int(s: str) -> int:
    try:
        return int(s)
    except ValueError:
        return 0
