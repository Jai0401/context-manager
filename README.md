# Agentic Memory Manager

A smart memory system with a separate Memory Manager agent that provides relevant context to main agents when they get stuck.

## Architecture

```
User Task → Main Agent → [error/stuck] → Memory Manager Agent → [relevant context] → Main Agent (resumes)
```

The core insight: **agents fail primarily due to lack of relevant context, not capability**. This system provides exactly the context needed, when it's needed.

## Quick Start

```bash
cd /data/.openclaw/workspace/projects/context-manager
pip install -r requirements.txt
python main.py
```

Then open `index.html` in your browser (or serve it).

## API Endpoints

### `POST /memory/augment`

The main endpoint. Call this when your agent encounters an error or gets stuck.

**Request:**
```json
{
  "task": "Build a REST API with FastAPI",
  "error_message": "AttributeError: 'AsyncSession' object has no attribute 'commit'",
  "agent_attempts": "restarted server, checked imports",
  "context_limit": 2000
}
```

**Response:**
```json
{
  "gap_analysis": ["async session handling patterns", "SQLAlchemy async methods"],
  "relevant_fragments": [
    {"id": "...", "content": "...", "type": "SYSTEM", "score": 0.89}
  ],
  "compressed_context": "## Suggested Approach\n- Use await session.commit()..."
}
```

### `POST /memory/store`

Store a new memory fragment.

```json
{
  "type": "LONG_TERM",
  "content": "Completed FastAPI project with SQLAlchemy async",
  "tags": ["fastapi", "sqlalchemy", "project"]
}
```

### `GET /memory/query?query=<text>&limit=10`

Semantic search across all memories.

### `GET /memory/stats`

Get memory counts by type.

### `POST /memory/seed`

Populate demo data for testing.

## Integration Examples

### Claude Code Integration

Add to your Claude Code environment or project setup:

```bash
export MEMORY_MANAGER_URL="http://localhost:8000"
export CLAUDE_CODE_HOOK_ERROR="memory_augment"
```

Or in your `CLAUDE.md` / project instructions:

```
When you encounter an error you can't resolve:
1. Call POST to http://localhost:8000/memory/augment
2. Include task description, error message, and what you tried
3. Use the returned context to inform your next attempt
```

### Generic Agent Integration (HTTP)

```python
import httpx

async def agent_with_memory_augment(task: str, error: str, attempts: str):
    # First attempt
    result = await attempt_task(task)
    
    if isinstance(result, Exception) or "error" in str(result).lower():
        # Call memory manager
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "http://localhost:8000/memory/augment",
                json={
                    "task": task,
                    "error_message": str(error),
                    "agent_attempts": attempts
                }
            )
            augmentation = response.json()
        
        # Use augmented context
        context = augmentation["compressed_context"]
        # Resume with context...
    
    return result
```

### OpenClaw Agent Integration

Add to your agent's workflow:

```javascript
// In your error handling
const memoryAugment = async (task, error, attempts) => {
  const response = await fetch('http://localhost:8000/memory/augment', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ task, error_message: error, agent_attempts: attempts })
  });
  return response.json();
};

// After error, before retry
const augmentation = await memoryAugment(currentTask, error, triedThese);
console.log('Context:', augmentation.compressed_context);
```

## Memory Types

| Type | Description | Lifespan |
|------|-------------|----------|
| `SHORT_TERM` | Current session, active tasks | ~24 hours |
| `LONG_TERM` | Past projects, completed work, lessons | Persistent |
| `SYSTEM` | Agent capabilities, tool usage, preferences | Static reference |

## Memory Fragment Schema

```json
{
  "id": "uuid",
  "type": "SHORT_TERM|LONG_TERM|SYSTEM",
  "content": "The actual memory content",
  "tags": "comma,separated,tags",
  "created_at": "2024-01-15T10:30:00",
  "last_accessed": "2024-01-15T11:45:00",
  "access_count": 12
}
```

## Memory Manager Logic

1. **Gap Detection**: Analyzes error + task to identify what information is missing
2. **Relevance Scoring**: Scores memories by semantic similarity × recency × access frequency
3. **Context Compression**: If total context exceeds limit, summarizes the most relevant pieces

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MINIMAX_API_KEY` | (empty) | Optional: Use MiniMax for smarter gap detection and compression |
| `PORT` | `8000` | Server port |

## Design Principles

- **Relevancy = semantic similarity × recency × access_frequency**
- **Compress old memories, prioritize frequently accessed**
- **Memory Manager is SEPARATE from main agent** — it's a different agent with a different job

## Tech Stack

- Python FastAPI (backend)
- SQLite (storage, no external deps)
- scikit-learn TF-IDF (embeddings, semantic search)
- MiniMax API (optional, for smarter gap detection)
- Single HTML file with Tailwind CSS (UI)