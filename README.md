# artesian-langchain

**LangChain + LangGraph memory adapters for [Artesian](https://github.com/aquifer-labs/artesian) — governed agent memory.**

Instead of writing directly to a raw vector store, your LangChain/LangGraph app routes memory operations through the `artesian` CLI:

- **Canonical storage & provenance (`ArtesianStore`)**: Non-session `put()` calls run through `artesian memory store` (`store_canonical`) with configured tag schema rules, degraded-text policy, provenance stamping, and unique `node_id = "<namespace>/<key>"` keys to avoid CAS collisions. Regular non-session `put()` does **not** run `QualifyGate`.
- **Working-session qualification (`scope="session"` & `ArtesianSaver`)**: Session-scoped writes pass through `qualify_session_store`, and governed `ArtesianSaver` checkpoints use structured JSON entry payloads with `--request-id`, `--branch`, and `--expected-revision` for idempotent retries and cross-agent OCF handoff.
- **Hybrid retrieval & MMR**: Queries route through `artesian memory find` with optional MMR diversification and Artesian v0.8+ metadata filters (`--project`, `--record-kind`, `--okf-type`, `--state-key`, `--infer-mode`, `--evidence-ref`, `--expires-at`, `--event-start`).
- **Context engineering middleware (`ArtesianContextMiddleware`)**: Minimal LangGraph Write / Select / Compress / Isolate helpers layered on top of `ArtesianStore`.

## Install

```bash
pip install artesian-langchain
```

You also need the `artesian` CLI installed and reachable on your `$PATH`:

```bash
# via Homebrew (macOS / Linux)
brew install aquifer-labs/tap/artesian

# or download a pre-built binary from
# https://github.com/aquifer-labs/artesian/releases
```

Verify installation:

```bash
artesian doctor
```

## Adapters

| Adapter | LangChain/LangGraph base class | What it does |
|---|---|---|
| `ArtesianStore` | `langgraph.store.base.BaseStore` | Long-term memory with unique `ns/key` `node_id`, `delete()` (retract/forget), `list_namespaces()`, filter-only `query=None`, `ttl -> expires_at`, and real RFC 3339 timestamps |
| `ArtesianSaver` | `langgraph.checkpoint.base.BaseCheckpointSaver` | Governed OCF session checkpoints using structured JSON entry payloads (`--request-id`, `--branch`, `--expected-revision`, `--entry-id`, `--entry-content`) |
| `ArtesianChatMessageHistory` | `langchain_core.chat_history.BaseChatMessageHistory` | Per-turn unique `node_id` records sorted chronologically by `(event_start, created_at, turn_index)` with `clear()` via `session lifecycle archive` |
| `ArtesianContextMiddleware` | Minimal callable / helper | LangGraph Write / Select / Compress / Isolate middleware over `ArtesianStore` |

---

## Usage

### 1. LangGraph Store (long-term memory)

```python
from artesian_langchain import ArtesianClient, ArtesianStore

client = ArtesianClient(
    binary="artesian",
    config="artesian.toml",  # optional
    backend="qdrant",        # "files" | "sqlite-vec" | "qdrant" | "okf"
    project="my-project",    # optional v0.8+ --project scope
)

store = ArtesianStore(
    client=client,
    default_scope="shared",
    agent_id="my-agent",
    mmr=True,
)

# Stores under node_id="user/prefs/ui" with real RFC 3339 event_start
# and optional ttl (minutes) -> expires_at.
# Note: non-session put() uses store_canonical (tag schema, degraded-text policy,
# provenance stamping) and does NOT run QualifyGate.
store.put(("user", "prefs"), "ui", {"theme": "dark", "lang": "en"}, ttl=60)

# Exact lookup by unique node_id
item = store.get(("user", "prefs"), "ui")

# Hybrid search (or filter-only find("") when query=None)
results = store.search(("user",), query="user interface preferences", limit=5)

# Enumerate namespaces and soft-retract (or hard_delete=True for memory forget)
namespaces = store.list_namespaces(prefix=("user",))
store.delete(("user", "prefs"), "ui")
```

### 2. LangGraph Checkpointer (governed OCF session handoff)

```python
from langgraph.graph import StateGraph
from artesian_langchain import ArtesianClient, ArtesianSaver

client = ArtesianClient(backend="sqlite-vec", project="my-project")
checkpointer = ArtesianSaver(client=client, agent_id_prefix="myapp", branch="main")

graph = StateGraph(...)
compiled = graph.compile(checkpointer=checkpointer)

result = compiled.invoke(
    {"messages": [{"role": "user", "content": "Hello"}]},
    config={"configurable": {"thread_id": "user-session-42"}},
)
```

### 3. LangChain Chat History (per-turn chronological history)

```python
from langchain_core.messages import AIMessage, HumanMessage
from artesian_langchain import ArtesianClient, ArtesianChatMessageHistory

client = ArtesianClient(project="my-project")
history = ArtesianChatMessageHistory(
    session_id="user-session-42",
    client=client,
    namespace="chat-history",
    scope="session",
    branch="main",
)

history.add_messages([
    HumanMessage(content="What's the capital of France?"),
    AIMessage(content="Paris."),
])

# Ordered chronologically by (event_start, created_at, turn_index)
for msg in history.messages:
    print(msg.type, msg.content)

# Archives the active governed session revision via `session lifecycle archive`
history.clear()
```

### 4. LangGraph Context Middleware (Write / Select / Compress / Isolate)

```python
from artesian_langchain import (
    ArtesianClient,
    ArtesianContextMiddleware,
    ContextMiddlewareConfig,
)

middleware = ArtesianContextMiddleware(
    client=ArtesianClient(project="my-project"),
    config=ContextMiddlewareConfig(namespace=("task", "42"), max_tokens=800),
)

middleware.write({"text": "Use RFC 3339 UTC timestamps across adapters."})
selected = middleware.select("timestamps")
packed = middleware.compress(selected)

# Strictly scoped child middleware for a subagent
sub_mw = middleware.isolate("reviewer")
node = sub_mw.as_node(query_key="query", output_key="context")
```

---

## Configuration

`ArtesianClient` accepts:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `binary` | `str` | `"artesian"` | Path or name of the artesian binary |
| `config` | `str \| None` | `None` | Path to `artesian.toml` config file |
| `root` | `str \| None` | `None` | Path to `.artesian` root directory |
| `backend` | `str \| None` | `None` | Backend override: `"files"`, `"sqlite-vec"`, `"qdrant"`, `"okf"` |
| `project` | `str \| None` | `None` | Optional default `--project` scope (v0.8+) |
| `cwd` | `str \| None` | `None` | Working directory for subprocesses |
| `env` | `dict[str, str]` | `{}` | Extra environment variables |
| `timeout` | `float` | `30.0` | Subprocess timeout in seconds |

## Transport design

All adapters shell out to the `artesian` CLI via `subprocess`:

- **Works wherever `artesian` is installed** — no Python SDK to maintain in lock-step
- **Consistent CLI governance** — `store_canonical` (tag schema, degraded-text policy, provenance), `qualify_session_store` / governed session checkpoints, OCF format, and token accounting
- **No direct database access** — the Python layer never touches Qdrant, SQLite, or file stores
- **Backward-compatible parsing** — accepts both JSON output and legacy plain-text `id=`/`node_id=` and tab-separated `memory find` output

## License

Apache-2.0 — see [LICENSE](LICENSE).
