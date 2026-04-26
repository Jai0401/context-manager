"""
ContextManager — the main public API for the context_manager package.
"""
import uuid
from typing import Dict, List, Any, Optional

from .storage import StorageBackend, SQLiteStorage, MemoryStorage
from .embeddings.tfidf import EmbeddingsIndex
from .memory.manager import MemoryManager, GapResult
from .seed_data import get_seed_memories


class ContextManager:
    """
    Drop-in memory augmentation for AI agents.

    Usage:
        from context_manager import ContextManager
        cm = ContextManager()
        result = cm.augment(task="Build a login form", error="TypeError: map undefined")
        print(result.gaps)
        print(result.context)
    """

    def __init__(
        self,
        storage: Optional[StorageBackend] = None,
        llm_provider: Optional[str] = None,
        db_path: Optional[str] = None,
    ):
        """
        Initialize the ContextManager.

        Args:
            storage: Storage backend. Defaults to SQLiteStorage (persistent).
                     Pass MemoryStorage() for in-memory/ephemeral mode.
            llm_provider: Specific LLM provider to use (e.g., "openai", "minimax").
                          Auto-detected from environment if not specified.
            db_path: Path for SQLite database. Defaults to ~/.context_manager/memory.db.
                     Ignored when storage is provided.
        """
        if storage is not None:
            self._storage = storage
        else:
            self._storage = SQLiteStorage(db_path=db_path)

        self._embeddings_index = EmbeddingsIndex()
        # Accumulate all content for full index rebuild
        self._pending_contents: list[str] = []
        self._pending_ids: list[str] = []
        self._memory_manager = MemoryManager(
            storage=self._storage,
            embeddings_index=self._embeddings_index,
            llm_provider=llm_provider,
        )
        self._sync_index()

    def _sync_index(self) -> None:
        """Rebuild the TF-IDF index from all stored memories."""
        all_memories = self._storage.get_all()
        self._pending_contents = [m["content"] for m in all_memories]
        self._pending_ids = [m["id"] for m in all_memories]
        if self._pending_contents:
            self._embeddings_index.fit(self._pending_contents, self._pending_ids)

    def add_memory(self, content: str, memory_type: str = "LONG_TERM", tags: List[str] = []) -> str:
        """
        Store a memory fragment.

        Args:
            content: The memory content.
            memory_type: One of "SHORT_TERM", "LONG_TERM", "SYSTEM".
            tags: Optional list of tag strings.

        Returns:
            The memory ID (UUID string).
        """
        if memory_type not in ("SHORT_TERM", "LONG_TERM", "SYSTEM"):
            raise ValueError(f"Invalid memory_type: {memory_type}. Must be SHORT_TERM, LONG_TERM, or SYSTEM.")

        memory_id = str(uuid.uuid4())
        self._storage.add(memory_id, memory_type, content, tags)
        # Accumulate and rebuild full index
        self._pending_contents.append(content)
        self._pending_ids.append(memory_id)
        self._embeddings_index.fit(list(self._pending_contents), list(self._pending_ids))
        return memory_id

    async def augment(
        self,
        task: str,
        error_message: str,
        agent_attempts: str = "",
        context_limit: int = 2000,
    ) -> GapResult:
        """
        Augment an agent's context by detecting knowledge gaps and retrieving relevant memories.

        Args:
            task: What the agent is trying to do.
            error_message: The error or problem encountered.
            agent_attempts: What the agent has already tried.
            context_limit: Maximum characters in the returned context.

        Returns:
            GapResult with gaps, relevant_memories, context, llm_used, total_found.
        """
        return await self._memory_manager.augment(task, error_message, agent_attempts, context_limit)

    def query(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Semantic search across all memories.

        Args:
            query: Search query string.
            limit: Maximum number of results to return.

        Returns:
            List of memory dicts with relevance scores.
        """
        results = self._embeddings_index.search(query, top_k=limit)
        memories = []
        for mem_id, score in results:
            mem = self._storage.get(mem_id)
            if mem:
                mem["relevance_score"] = score
                memories.append(mem)
        return memories

    def stats(self) -> Dict[str, int]:
        """Return memory counts by type."""
        return self._storage.stats()

    def seed_demo_data(self) -> int:
        """
        Populate the memory store with demo seed data (13 memories).

        Returns:
            Number of memories seeded.
        """
        seeds = get_seed_memories()
        for seed in seeds:
            self.add_memory(
                content=seed["content"],
                memory_type=seed["type"],
                tags=seed.get("tags", "").split(",") if seed.get("tags") else [],
            )
        return len(seeds)

    def clear(self) -> None:
        """Delete all stored memories and reset the index."""
        self._storage.clear()
        self._embeddings_index = EmbeddingsIndex()
        self._pending_contents = []
        self._pending_ids = []
