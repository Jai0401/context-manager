# context_manager

**Memory augmentation SDK for AI agents** — detect knowledge gaps, retrieve relevant context, and synthesize actionable guidance in 3 lines of code.

```
pip install context-manager
```

```python
from context_manager import ContextManager

cm = ContextManager()
result = cm.augment(
    task="Build a React login form",
    error="TypeError: map undefined",
    attempts="users.map()",
)
print(result.gaps)     # ['Initialize arrays with default empty values...', ...]
print(result.context)  # Synthesized context with gap hints and relevant memories
```

## Features

- **Gap Detection** — identifies what knowledge is missing from the agent's context (LLM-powered or rule-based fallback)
- **Semantic Search** — TF-IDF embeddings index all memories for relevance-ranked retrieval
- **Context Compression** — synthesizes relevant memories into focused, actionable guidance
- **Multi-LLM Support** — auto-detects OpenAI, Anthropic, Groq, Ollama, LM Studio, MiniMax, DeepSeek from env vars
- **No Server Required** — runs in-process alongside your agent
- **Persistent or Ephemeral** — SQLite for persistence, or in-memory for short-lived agents

## Quick Start

### Installation

```bash
pip install context-manager
```

### 3-Line Integration

```python
from context_manager import ContextManager

cm = ContextManager()  # Uses SQLite at ~/.context_manager/memory.db
```

### Store a Memory

```python
cm.add_memory(
    "SQLAlchemy async sessions require await session.commit()",
    memory_type="LONG_TERM",
    tags=["sqlalchemy", "async", "database"],
)
```

### Augment an Agent

```python
result = await cm.augment(
    task="Build a FastAPI endpoint with database access",
    error="AsyncSession has no attribute 'commit'",
    attempts="session.commit()",  # sync commit on async session
)
print(result.gaps)           # list of detected knowledge gaps
print(result.context)        # synthesized context with hints
print(result.relevant_memories)  # top-ranked memories
print(result.llm_used)       # True if LLM was used
```

### Semantic Query

```python
results = cm.query("SQLAlchemy async sessions", limit=5)
for mem in results:
    print(mem["content"])
```

### Stats & Management

```python
cm.stats()       # {'SHORT_TERM': 2, 'LONG_TERM': 8, 'SYSTEM': 3, 'total': 13}
cm.seed_demo_data()  # populate with 13 demo memories
cm.clear()          # reset all memories
```

## Storage Options

**SQLite (default)** — persists to `~/.context_manager/memory.db`:
```python
cm = ContextManager()  # Uses SQLite
cm = ContextManager(db_path="/path/to/custom.db")
```

**In-memory (ephemeral agents)**:
```python
from context_manager import MemoryStorage
cm = ContextManager(storage=MemoryStorage())
```

## LLM Providers

Set any of these environment variables — the first available one is auto-selected:

| Provider | Environment Variable |
|----------|---------------------|
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Groq | `GROQ_API_KEY` |
| Ollama | `OLLAMA_BASE_URL` |
| LM Studio | `LM_STUDIO_BASE_URL` |
| MiniMax | `MINIMAX_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |

Specify a provider explicitly:
```python
cm = ContextManager(llm_provider="openai")
```

If no LLM is available, gap detection falls back to a rule-based system with 50+ keyword patterns.

## API Reference

### `ContextManager`

```python
class ContextManager:
    def __init__(
        self,
        storage: Optional[StorageBackend] = None,  # default: SQLiteStorage
        llm_provider: Optional[str] = None,       # auto-detect from env
        db_path: Optional[str] = None,            # default: ~/.context_manager/memory.db
    )

    def add_memory(self, content: str, memory_type: str = "LONG_TERM", tags: List[str] = []) -> str:
        """Store a memory. Returns memory ID."""

    async def augment(self, task: str, error_message: str, agent_attempts: str = "", context_limit: int = 2000) -> GapResult:
        """Main augmentation pipeline."""

    def query(self, query: str, limit: int = 10) -> List[Dict]:
        """Semantic search across all memories."""

    def stats(self) -> Dict[str, int]:
        """Memory counts by type."""

    def seed_demo_data(self) -> int:
        """Add 13 demo memories. Returns count."""

    def clear(self) -> None:
        """Delete all memories."""
```

### `GapResult`

```python
@dataclass
class GapResult:
    gaps: List[str]           # detected knowledge gaps
    relevant_memories: List[Dict]  # top-ranked memories with scores
    context: str              # synthesized context string
    llm_used: bool            # True if LLM was used
    total_found: int          # total memories found
```

### `MemoryTypes`

- `SHORT_TERM` — current session context
- `LONG_TERM` — persistent lessons and past projects
- `SYSTEM` — agent capabilities and error handling patterns

## Architecture

```
context_manager/
├── core.py           # ContextManager public API
├── seed_data.py      # 13 demo memories
├── storage/          # Storage backends
│   ├── sqlite_storage.py   # SQLite (default, persistent)
│   └── memory_storage.py   # In-memory (ephemeral)
├── embeddings/       # Semantic search
│   └── tfidf.py      # TF-IDF via scikit-learn
├── llm/              # LLM integration
│   ├── config.py     # Env var detection for 8 providers
│   └── client.py      # Unified multi-provider client
└── memory/           # Core logic
    └── manager.py    # Gap detection, scoring, compression
```

## License

MIT
