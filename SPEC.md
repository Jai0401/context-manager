# Agentic Memory Manager — Specification

## 1. Concept & Vision

A memory system that thinks before it speaks. When an agent gets stuck or hits an error, a separate Memory Manager agent kicks in, diagnoses the context gap, and surfaces exactly what's needed — no more, no less. The interface feels like watching a support specialist trace through notes in real-time: focused, intelligent, and fast.

The demo UI is dark and terminal-inspired, like watching a live debugging session in a sci-fi movie.

## 2. Design Language

- **Aesthetic**: Dark terminal / sci-fi ops console
- **Colors**:
  - Background: `#0f0f1a`
  - Surface: `#1a1a2e`
  - Border: `#2d2d44`
  - Primary accent: `#6366f1` (indigo)
  - Success/relevant: `#22c55e`
  - Warning/gap: `#f59e0b`
  - Error: `#ef4444`
  - Text primary: `#e2e8f0`
  - Text muted: `#64748b`
- **Typography**: JetBrains Mono for all text (monospace, ops feel)
- **Motion**: Subtle fade-ins (200ms), pulse on active agent calls, slide-in for memory fragments
- **Icons**: Lucide-style inline SVGs

## 3. Layout & Structure

```
┌─────────────────────────────────────────────────────────┐
│  AGENTIC MEMORY MANAGER           [Stats] [Clear]       │
├────────────────────────┬────────────────────────────────┤
│   MAIN AGENT PANEL     │    MEMORY MANAGER PANEL         │
│                        │                                 │
│  [Task Input]          │  Gap Analysis                   │
│  [Simulate Error Btn]  │  → what's missing               │
│                        │                                 │
│  Error Display         │  Context Fragments              │
│  ┌──────────────────┐  │  [relevance bars]                │
│  │ error trace here │  │                                 │
│  └──────────────────┘  │  Compressed Context Output      │
│                        │  ┌────────────────────────┐     │
│  Resumed Response      │  │ final context to feed  │     │
│  (after memory aug)    │  └────────────────────────┘     │
│                        │                                 │
├────────────────────────┴────────────────────────────────┤
│  MEMORY BROWSER                                          │
│  [SHORT_TERM] [LONG_TERM] [SYSTEM] tabs                  │
│  Memory fragments list with type, content preview, meta │
└─────────────────────────────────────────────────────────┘
```

## 4. Features & Interactions

### Memory Storage
- `short_term_memory`: today's session, current task context (auto-expires after 24h)
- `long_term_memory`: past projects, completed tasks, lessons learned (persistent)
- `system_context`: agent capabilities, tools, preferences (static reference)
- Each fragment: id, type, content, embedding, created_at, last_accessed, access_count, tags

### API Endpoints
- `POST /memory/store` — store a memory fragment with type/content/tags
- `GET /memory/query?query=<text>` — semantic search memories
- `GET /memory/stats` — return counts by type
- `POST /memory/augment` — core endpoint
  - Input: `task`, `error_message`, `agent_attempts`
  - Output: `gap_analysis`, `relevant_fragments` (with scores), `compressed_context`
- `POST /memory/seed` — populate with demo data

### Memory Manager Logic (MiniMax-powered)
1. **Gap Detection**: Ask MiniMax "given this error and task, what info is likely missing?"
2. **Relevance Scoring**: For each stored fragment, score 0-1 based on:
   - Semantic similarity to gap areas
   - Recency (newer = higher)
   - Access frequency (frequently accessed = more reliable)
3. **Context Compression**: If total context > 2000 tokens, summarize the most relevant pieces

### Demo Scenario
Pre-seeded memories about:
- A Python FastAPI project with specific patterns
- A bug related to async/await in FastAPI
- Agent's preferred approach to debugging
- System tools available (git, docker, sqlite)

When user clicks "Simulate Error", the main agent panel shows:
- Task: "Build a REST API with FastAPI and add auth"
- Error: "AttributeError: 'AsyncSession' object has no attribute 'commit'"
- Agent tried: restaring server, checking imports

Memory Manager responds with:
- Gap: missing context about SQLAlchemy async session patterns
- Relevant fragments with scores
- Final compressed context

## 5. Component Inventory

### Header
- Logo/title, stats badge (total memories), clear button

### Main Agent Panel
- Textarea for task input (pre-filled with demo)
- "Simulate Error" button — triggers demo scenario
- Error display box (red border, monospace)
- Response box (after memory augmentation, green accent)

### Memory Manager Panel
- Gap Analysis box (amber highlight)
- Fragment list with relevance bars (indigo fill, width = score%)
- Compressed context output box
- "Calling Memory Manager..." loading state with pulse animation

### Memory Browser
- Tab bar for SHORT_TERM / LONG_TERM / SYSTEM
- Scrollable list of memory cards
- Each card: type badge, content preview (truncated), tags, meta (age, access count)

## 6. Technical Approach

### Backend: Python FastAPI
- `main.py`: FastAPI app with all endpoints
- `database.py`: SQLite setup with 3 tables
- `memory_manager.py`: MiniMax-powered gap detection, relevance scoring, compression
- `embeddings.py`: Simple TF-IDF based embeddings (no heavy deps) using scikit-learn
- `seed_data.py`: Demo memory fragments

### Database Schema
```sql
CREATE TABLE memories (
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL,  -- SHORT_TERM, LONG_TERM, SYSTEM
  content TEXT NOT NULL,
  embedding BLOB,
  created_at TIMESTAMP,
  last_accessed TIMESTAMP,
  access_count INTEGER DEFAULT 0,
  tags TEXT  -- comma-separated
);
```

### API Design
```
POST /memory/store
  body: { type, content, tags, embedding? }
  returns: { id, created }

GET /memory/query?query=<text>&limit=10
  returns: [{ id, content, score, type, tags }]

POST /memory/augment
  body: { task, error_message, agent_attempts, context_limit? }
  returns: {
    gap_analysis,
    relevant_fragments: [{ id, content, score, type }],
    compressed_context
  }

GET /memory/stats
  returns: { short_term: N, long_term: N, system: N }

POST /memory/seed
  returns: { seeded: N }
```

### Frontend: Single HTML file
- Tailwind CSS via CDN
- Vanilla JS, no build step
- Fetch API for backend calls
- Polling fallback if backend unavailable

### Dependencies
- fastapi
- uvicorn
- scikit-learn (for TF-IDF embeddings)
- miniMax-python (or direct HTTP to MiniMax API)

## 7. File Structure
```
/data/.openclaw/workspace/projects/context-manager/
├── SPEC.md
├── README.md
├── main.py              # FastAPI app
├── database.py          # SQLite setup
├── memory_manager.py    # Gap detection, scoring, compression
├── embeddings.py        # TF-IDF embeddings
├── seed_data.py         # Demo memory data
├── requirements.txt
└── index.html           # Web UI
```