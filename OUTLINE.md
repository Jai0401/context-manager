# Agentic Memory Manager — Project Outline

**Date:** 2026-04-25
**Status:** Researching + Building

---

## Core Concept

A **separate memory manager agent** that sits on top of an agent's short-term and long-term memories. When the main agent gets stuck or hits an error, it calls the memory manager — which reasons about WHAT context is missing, retrieves only relevant fragments, compresses if needed, and returns just enough to unstick the agent.

**Key insight:** Memory management as a delegated reasoning service, not a fixed retrieval pipeline.

---

## Architecture

```
User Task → Main Agent → [error/stuck] → Memory Manager Agent → [relevant context] → Main Agent (resumes)
```

### Memory Types
| Type | Description | TTL |
|------|-------------|-----|
| SHORT_TERM | Today's session, current task context | End of session |
| LONG_TERM | Past projects, completed tasks, lessons learned | Until pruned |
| SYSTEM | Agent capabilities, tools, preferences | Permanent |

### Core Components

1. **Context Gap Detector**
   - Input: current task + error message + what agent tried
   - Output: description of WHAT information is missing

2. **Relevance Ranker**
   - Score each memory fragment 0-1
   - Formula: semantic_similarity × recency × access_frequency

3. **Context Compressor**
   - If total context > token threshold, summarize
   - Preserve key facts, drop verbose details

4. **Memory Pruner**
   - Decide what to keep vs forget after each task
   - Based on: access count, recency, task relevance

---

## Differentiation from RAG

| RAG | Agentic Memory Manager |
|-----|------------------------|
| Find everything that matches keywords | Understand what would UNSTICK this agent |
| Vector similarity search | Agent reasoning about context gaps |
| Fixed retrieval pipeline | On-demand, diagnosed retrieval |
| Returns documents | Returns synthesized context |

---

## Existing Work (to research)
- MemGPT / Letta — memory tiering
- LangChain memory
- AutoGen memory
- CrewAI memory
- RAG systems

---

## To Build
1. Memory Manager Agent (core logic)
2. Web UI for testing
3. Integration docs for Claude Code + other agents
4. Backend API (FastAPI + SQLite)

---

## Open Questions
- When does memory manager get called? (error? loop? proactive?)
- How does it diagnose "what's missing"?
- Is this actually novel or just RAG with a marketing label?
