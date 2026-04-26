"""
Memory Manager Agent — core logic for gap detection, relevance scoring, and context compression.
Uses MiniMax API for intelligent analysis.
"""

import os
import httpx
from typing import Dict, List, Any, Optional
from datetime import datetime

MINIMAX_API_KEY = os.getenv("MINIMAX_API_KEY", "")
MINIMAX_BASE_URL = "https://api.minimax.chat/v1"

# Fallback prompt templates when no API key
GAP_DETECTION_PROMPT = """You are a memory analyst. Given an error and task, identify what information is MISSING.

Task: {task}
Error: {error}
What agent tried: {attempts}

Identify 3-5 specific pieces of information that would help resolve this error.
Format as a bullet list of knowledge gaps."""

CONTEXT_COMPRESSION_PROMPT = """You are a context compressor. Given retrieved memory fragments, synthesize a focused response.

Task: {task}
Error: {error}

Memory fragments retrieved:
{memories}

Provide a concise context summary (max 500 words) with:
1. What's likely missing (based on gaps)
2. Relevant patterns from memory
3. Suggested approach"""


class MemoryManagerAgent:
    """The agent that analyzes gaps, scores relevance, and compresses context."""
    
    def __init__(self, db_path: str, embeddings):
        self.db_path = db_path
        self.embeddings = embeddings
        self.gap_cache: Dict[str, List[str]] = {}
    
    async def detect_gaps(self, task: str, error: str, attempts: str) -> List[str]:
        """Use MiniMax to detect what's missing from the agent's context."""
        if MINIMAX_API_KEY:
            return await self._detect_gaps_llm(task, error, attempts)
        return self._detect_gaps_fallback(task, error, attempts)
    
    async def _detect_gaps_llm(self, task: str, error: str, attempts: str) -> List[str]:
        """Use MiniMax to detect gaps."""
        prompt = GAP_DETECTION_PROMPT.format(
            task=task,
            error=error,
            attempts=attempts
        )
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{MINIMAX_BASE_URL}/text/chatcompletion_v2",
                    headers={
                        "Authorization": f"Bearer {MINIMAX_API_KEY}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": "MiniMax-Text-01",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 500
                    }
                )
                
                if response.status_code == 200:
                    result = response.json()
                    content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                    # Parse bullets into list
                    gaps = [line.strip("- ").strip() for line in content.split("\n") if line.strip().startswith("-")]
                    return gaps[:5]
        except Exception as e:
            print(f"MiniMax API error: {e}")
        
        return self._detect_gaps_fallback(task, error, attempts)
    
    def _detect_gaps_fallback(self, task: str, error: str, attempts: str) -> List[str]:
        """Rule-based gap detection fallback."""
        error_lower = error.lower()
        gaps = []
        
        # Common gap patterns
        if "async" in error_lower or "await" in error_lower:
            gaps.append("Async/await patterns and proper usage with the framework")
        if "attribute" in error_lower or "has no attribute" in error_lower:
            gaps.append("Object structure and available methods")
        if "import" in error_lower or "module" in error_lower:
            gaps.append("Import paths and module structure")
        if "database" in error_lower or "session" in error_lower or "commit" in error_lower:
            gaps.append("Database session management and transaction patterns")
        if "auth" in error_lower or "token" in error_lower or "jwt" in error_lower:
            gaps.append("Authentication flow and token handling")
        if "permission" in error_lower or "denied" in error_lower:
            gaps.append("Permission scopes and authorization checks")
        
        # Task-specific gaps
        if "fastapi" in task.lower() or "api" in task.lower():
            gaps.append("FastAPI route patterns and dependency injection")
        if "database" in task.lower() or "sql" in task.lower():
            gaps.append("ORM patterns and query construction")
        
        return gaps[:5]
    
    def score_relevance(self, memory: Dict[str, Any], gaps: List[str], task: str) -> float:
        """Calculate relevance score for a memory fragment."""
        score = memory.get('relevance_score', 0.0)
        
        # Boost by recency (last accessed)
        last_accessed = memory.get('last_accessed', '')
        if last_accessed:
            try:
                from datetime import datetime
                if isinstance(last_accessed, str):
                    last_dt = datetime.fromisoformat(last_accessed.replace('Z', '+00:00'))
                else:
                    last_dt = last_accessed
                hours_ago = (datetime.now() - last_dt.replace(tzinfo=None)).total_seconds() / 3600
                recency_boost = max(0, 1 - (hours_ago / 168))  # Max boost for <1 week
                score = score * 0.7 + (recency_boost * 0.3 * 1.0)
            except:
                pass
        
        # Boost by access frequency
        access_count = memory.get('access_count', 0)
        freq_boost = min(1.0, access_count / 10)
        score = score * 0.8 + (freq_boost * 0.2 * 0.5)
        
        # Boost if memory type matches task
        mem_type = memory.get('type', '')
        task_lower = task.lower()
        if mem_type == 'SYSTEM' and any(k in task_lower for k in ['tool', 'command', 'setup', 'install']):
            score += 0.2
        if mem_type == 'LONG_TERM' and any(k in task_lower for k in ['project', 'build', 'implement']):
            score += 0.15
        
        return min(1.0, score)
    
    async def compress_context(self, task: str, error: str, memories: List[Dict], gaps: List[str]) -> str:
        """Compress retrieved memories into a focused context response."""
        if MINIMAX_API_KEY and memories:
            return await self._compress_context_llm(task, error, memories, gaps)
        return self._compress_context_fallback(task, error, memories, gaps)
    
    async def _compress_context_llm(self, task: str, error: str, memories: List[Dict], gaps: List[str]) -> str:
        """Use MiniMax to compress context."""
        mem_text = "\n".join([
            f"- [{m['type']}] {m['content'][:200]}... (score: {m.get('final_score', 0):.2f})"
            for m in memories
        ])
        
        prompt = CONTEXT_COMPRESSION_PROMPT.format(
            task=task,
            error=error,
            memories=mem_text
        )
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{MINIMAX_BASE_URL}/text/chatcompletion_v2",
                    headers={
                        "Authorization": f"Bearer {MINIMAX_API_KEY}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": "MiniMax-Text-01",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 800
                    }
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get("choices", [{}])[0].get("message", {}).get("content", "")
        except Exception as e:
            print(f"MiniMax compression error: {e}")
        
        return self._compress_context_fallback(task, error, memories, gaps)
    
    def _compress_context_fallback(self, task: str, error: str, memories: List[Dict], gaps: List[str]) -> str:
        """Fallback compression without LLM."""
        context_parts = []
        
        # Gaps section
        context_parts.append("## Likely Knowledge Gaps\n")
        for i, gap in enumerate(gaps, 1):
            context_parts.append(f"{i}. {gap}")
        
        # Relevant memories
        context_parts.append("\n## Relevant Past Context\n")
        for mem in memories[:5]:
            context_parts.append(f"**[{mem['type']}]** {mem['content'][:300]}")
            if mem.get('tags'):
                context_parts.append(f"   Tags: {mem['tags']}")
            context_parts.append("")
        
        # Suggested approach based on patterns
        context_parts.append("## Suggested Approach\n")
        if any("async" in e.lower() for e in [error, task]):
            context_parts.append("- Ensure proper async session handling with SQLAlchemy")
            context_parts.append("- Use async context manager for database operations")
        if "attribute" in error.lower():
            context_parts.append("- Check object initialization and method availability")
        
        return "\n".join(context_parts)
    
    async def augment(self, task: str, error_message: str, agent_attempts: str, context_limit: int = 2000) -> Dict[str, Any]:
        """
        Main augmentation pipeline:
        1. Detect gaps
        2. Search memories
        3. Score relevance
        4. Compress context
        """
        # Step 1: Detect what's missing
        gaps = await self.detect_gaps(task, error_message, agent_attempts)
        
        # Step 2: Build search query from gaps + task + error
        search_query = f"{task} {error_message} {' '.join(gaps)}"
        
        # Step 3: Search all memory types
        all_memories = []
        for mem_type in ['SYSTEM', 'LONG_TERM', 'SHORT_TERM']:
            results = self.embeddings.search_memories(search_query, memory_type=mem_type, top_k=5)
            all_memories.extend(results)
        
        # Step 4: Score and sort
        scored_memories = []
        for mem in all_memories:
            final_score = self.score_relevance(mem, gaps, task)
            mem['final_score'] = final_score
            scored_memories.append(mem)
        
        scored_memories.sort(key=lambda x: x['final_score'], reverse=True)
        
        # Take top memories that fit in limit
        top_memories = []
        total_chars = 0
        for mem in scored_memories:
            mem_len = len(mem['content'])
            if total_chars + mem_len > context_limit * 2:  # rough char estimate
                break
            top_memories.append(mem)
            total_chars += mem_len
        
        # Step 5: Compress if needed
        if len(top_memories) > 5 or total_chars > 1500:
            compressed = await self.compress_context(task, error_message, top_memories, gaps)
        else:
            compressed = self._compress_context_fallback(task, error_message, top_memories, gaps)
        
        return {
            "gap_analysis": gaps,
            "relevant_fragments": [
                {
                    "id": m['id'],
                    "content": m['content'][:200] + "..." if len(m['content']) > 200 else m['content'],
                    "type": m['type'],
                    "score": round(m['final_score'], 3),
                    "tags": m.get('tags', '')
                }
                for m in top_memories[:8]
            ],
            "compressed_context": compressed
        }