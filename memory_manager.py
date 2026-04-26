"""
Memory Manager Agent — core logic for gap detection, relevance scoring, and context compression.
Uses LLM for intelligent analysis (with multi-provider support) + rule-based fallback.
"""
import os
from typing import Dict, List, Any, Optional
from llm_client import (
    create_llm_client, detect_gaps_fallback,
    GAP_DETECTION_SYSTEM, GAP_DETECTION_PROMPT, COMPRESSION_SYSTEM, COMPRESSION_PROMPT
)

class MemoryManagerAgent:
    """The agent that analyzes gaps, scores relevance, and compresses context."""
    
    def __init__(self, db_path: str, embeddings, llm_provider: Optional[str] = None):
        self.db_path = db_path
        self.embeddings = embeddings
        self.llm = create_llm_client(llm_provider)
        self.use_llm = self.llm is not None
    
    async def detect_gaps(self, task: str, error: str, attempts: str) -> List[str]:
        """Detect what's missing from the agent's context."""
        if self.use_llm:
            try:
                return await self._detect_gaps_llm(task, error, attempts)
            except Exception as e:
                print(f"LLM gap detection failed: {e}")
                return detect_gaps_fallback(task, error, attempts)
        return detect_gaps_fallback(task, error, attempts)
    
    async def _detect_gaps_llm(self, task: str, error: str, attempts: str) -> List[str]:
        """Use LLM to detect gaps."""
        prompt = GAP_DETECTION_PROMPT.format(task=task, error=error, attempts=attempts)
        
        response = await self.llm.complete(
            prompt=prompt,
            system=GAP_DETECTION_SYSTEM,
            temperature=0.3
        )
        
        # Parse numbered list
        gaps = []
        for line in response.strip().split("\n"):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-") or line.startswith("•")):
                # Remove leading number/bullet
                content = line.lstrip("0123456789.-•) ").strip()
                if content:
                    gaps.append(content)
        
        return gaps[:5] if gaps else detect_gaps_fallback(task, error, attempts)
    
    def score_relevance(self, memory: Dict[str, Any], gaps: List[str], task: str, error: str) -> float:
        """Calculate multi-factor relevance score."""
        base_score = memory.get('relevance_score', 0.0)
        
        # Factor 1: TF-IDF similarity (already computed)
        score = base_score * 0.5
        
        # Factor 2: Access frequency boost
        access_count = memory.get('access_count', 0)
        freq_boost = min(0.2, access_count * 0.02)
        score += freq_boost
        
        # Factor 3: Keyword overlap with gaps and error
        if gaps:
            gap_text = " ".join(gaps).lower()
            error_words = set(error.lower().split())
            task_words = set(task.lower().split())
            mem_words = set(memory.get('content', '').lower().split())
            
            gap_overlap = len(mem_words & set(gap_text.split())) / max(1, len(gap_text.split()))
            error_overlap = len(mem_words & error_words) / max(1, len(error_words))
            task_overlap = len(mem_words & task_words) / max(1, len(task_words))
            
            score += (gap_overlap * 0.15 + error_overlap * 0.1 + task_overlap * 0.05)
        
        # Factor 4: Type relevance
        mem_type = memory.get('type', '')
        error_lower = error.lower()
        
        if mem_type == 'SYSTEM' and any(k in error_lower for k in ['tool', 'command', 'permission', 'unauthorized']):
            score += 0.15
        if mem_type == 'LONG_TERM' and any(k in error_lower for k in ['pattern', 'implement', 'build', 'project']):
            score += 0.1
        if mem_type == 'SHORT_TERM' and any(k in error_lower for k in ['current', 'today', 'session']):
            score += 0.1
        
        return min(1.0, max(0.0, score))
    
    def deduplicate_memories(self, memories: List[Dict]) -> List[Dict]:
        """Remove duplicate/near-duplicate memories."""
        seen_content = set()
        deduped = []
        
        for mem in memories:
            # Normalize content for comparison
            normalized = mem['content'].lower().strip()[:100]
            if normalized not in seen_content:
                seen_content.add(normalized)
                deduped.append(mem)
        
        return deduped
    
    async def compress_context(self, task: str, error: str, memories: List[Dict], gaps: List[str]) -> str:
        """Compress memories into focused context."""
        # Deduplicate first
        memories = self.deduplicate_memories(memories)
        
        if not memories:
            return "No relevant memories found. Proceed with general knowledge."
        
        if self.use_llm and len(memories) <= 8:
            try:
                return await self._compress_context_llm(task, error, memories, gaps)
            except Exception as e:
                print(f"LLM compression failed: {e}")
                return self._compress_fallback(task, error, memories, gaps)
        
        return self._compress_fallback(task, error, memories, gaps)
    
    async def _compress_context_llm(self, task: str, error: str, memories: List[Dict], gaps: List[str]) -> str:
        """Use LLM to compress context."""
        mem_text = "\n".join([
            f"- [{m['type']}] {m['content'][:250]}"
            for m in memories[:6]
        ])
        
        prompt = COMPRESSION_PROMPT.format(
            task=task,
            error=error,
            memories=mem_text
        )
        
        return await self.llm.complete(
            prompt=prompt,
            system=COMPRESSION_SYSTEM,
            temperature=0.2
        )
    
    def _compress_fallback(self, task: str, error: str, memories: List[Dict], gaps: List[str]) -> str:
        """Fallback compression without LLM."""
        parts = []
        
        # Gaps section
        if gaps:
            parts.append("## 🔍 Likely Knowledge Gaps\n")
            for i, gap in enumerate(gaps, 1):
                parts.append(f"{i}. {gap}")
            parts.append("")
        
        # Relevant memories
        parts.append("## 📚 Relevant Past Context\n")
        for mem in memories[:5]:
            content = mem['content'][:300]
            if len(mem['content']) > 300:
                content += "..."
            parts.append(f"**[{mem['type']}]** {content}")
            if mem.get('tags'):
                parts.append(f"   _Tags: {', '.join(mem.get('tags', []))}_")
            parts.append("")
        
        # Error-specific suggestions
        error_lower = error.lower()
        suggestions = []
        
        if "map of undefined" in error_lower or "cannot read property" in error_lower:
            suggestions.append("→ Initialize arrays with default empty values: `useState([])` or `const items = items ?? []`")
        if "connection refused" in error_lower or "database" in error_lower:
            suggestions.append("→ Check if database service is running and connection string is correct")
        if "permission" in error_lower or "denied" in error_lower:
            suggestions.append("→ Verify file/service permissions and API key scopes")
        if "async" in error_lower or "await" in error_lower:
            suggestions.append("→ Ensure all async operations are properly awaited and wrapped in try/catch")
        if "typeerror" in error_lower:
            suggestions.append("→ Add type checking and verify object structures before use")
        
        if suggestions:
            parts.append("## 💡 Quick Fixes\n")
            for s in suggestions:
                parts.append(s)
        
        return "\n".join(parts)
    
    async def augment(self, task: str, error_message: str, agent_attempts: str, context_limit: int = 2000) -> Dict[str, Any]:
        """
        Main augmentation pipeline:
        1. Detect gaps (LLM or fallback)
        2. Search memories
        3. Score and deduplicate
        4. Compress context
        """
        # Step 1: Detect gaps
        gaps = await self.detect_gaps(task, error_message, agent_attempts)
        
        # Step 2: Build search query
        search_query = f"{task} {error_message} {' '.join(gaps) if gaps else ''}"
        
        # Step 3: Search all memory types
        all_memories = []
        for mem_type in ['SYSTEM', 'LONG_TERM', 'SHORT_TERM']:
            try:
                results = self.embeddings.search_memories(search_query, memory_type=mem_type, top_k=8)
                all_memories.extend(results)
            except Exception as e:
                print(f"Search error for {mem_type}: {e}")
        
        # Step 4: Score and deduplicate
        scored = []
        seen_ids = set()
        for mem in all_memories:
            if mem['id'] in seen_ids:
                continue
            score = self.score_relevance(mem, gaps, task, error_message)
            mem['final_score'] = round(score, 3)
            scored.append(mem)
            seen_ids.add(mem['id'])
        
        # Sort by score
        scored.sort(key=lambda x: x['final_score'], reverse=True)
        
        # Filter low-score results
        scored = [m for m in scored if m['final_score'] > 0.05]
        
        # Step 5: Compress context
        compressed = await self.compress_context(task, error_message, scored, gaps)
        
        return {
            "gap_analysis": gaps,
            "relevant_fragments": [
                {
                    "id": m['id'],
                    "content": m['content'][:200] + "..." if len(m['content']) > 200 else m['content'],
                    "type": m['type'],
                    "score": m['final_score'],
                    "tags": m.get('tags', '')
                }
                for m in scored[:8]
            ],
            "compressed_context": compressed,
            "llm_used": self.use_llm,
            "total_memories_found": len(scored)
        }
