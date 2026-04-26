# Context Manager

**Agentic Memory Manager** — A smart memory system that provides relevant context to AI agents when they encounter errors or get stuck.

## What It Does

When your AI coding assistant fails at a task, Context Manager:
1. **Detects knowledge gaps** — figures out what the agent doesn't know
2. **Searches memory** — finds relevant past experiences and lessons
3. **Provides actionable context** — gives the agent what it needs to succeed

## Live Demo

- **Frontend**: https://jaimingodhani.me/context-manager/ (GitHub Pages)
- **Backend**: Run locally with `python main.py` on port 8090

## Features

- **Multi-LLM Support**: Works with OpenAI, Anthropic, Groq, Ollama, LM Studio, MiniMax, DeepSeek, or any OpenAI-compatible API
- **Semantic Memory Search**: TF-IDF powered retrieval across SHORT_TERM, LONG_TERM, and SYSTEM memories
- **Intelligent Gap Detection**: Uses LLM to identify what knowledge is missing (with rule-based fallback)
- **Context Compression**: Synthesizes relevant memories into focused, actionable suggestions
- **Auto-Seeding**: Pre-populated with demo memories covering FastAPI, React, System Design

## Quick Start

```bash
git clone https://github.com/Jai0401/context-manager.git
cd context-manager
pip install -r requirements.txt
export MINIMAX_API_KEY="your-key"  # optional, falls back to rule-based
python main.py
```

Server starts at `http://localhost:8090`

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/memory/stats` | Memory counts by type |
| `POST` | `/memory/augment` | **Main endpoint** — get context for a task/error |
| `GET` | `/memory/browse` | List all memories |
| `POST` | `/memory/store` | Add a new memory |
| `GET` | `/llm/providers` | List available LLM providers |
| `POST` | `/llm/configure` | Configure a custom LLM |

## Example Usage

```bash
curl -X POST http://localhost:8090/memory/augment \
  -H "Content-Type: application/json" \
  -d '{
    "task": "Write FastAPI endpoint with PostgreSQL",
    "error_message": "psycopg2.OperationalError: connection refused",
    "agent_attempts": "Used create_engine with postgresql://user:pass@localhost/mydb"
  }'
```

## Memory Types

- **SHORT_TERM**: Recent, session-specific context (UI state, current work)
- **LONG_TERM**: Persistent lessons, completed projects, patterns learned
- **SYSTEM**: Agent preferences, tool knowledge, configuration

## Tech Stack

FastAPI + SQLite + TF-IDF (scikit-learn) + LLM augmentation
