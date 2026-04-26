"""
context_manager — Memory augmentation SDK for AI agents.

3-line drop-in:
    from context_manager import ContextManager
    cm = ContextManager()
    result = cm.augment(task="...", error="...", attempts="...")

Environment variables (auto-detected):
    OPENAI_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY,
    OLLAMA_BASE_URL, LM_STUDIO_BASE_URL, MINIMAX_API_KEY, DEEPSEEK_API_KEY

Storage:
    - SQLite (default): persists to ~/.context_manager/memory.db
    - In-memory: pass storage=MemoryStorage() to ContextManager()
"""

from .core import ContextManager
from .memory.manager import GapResult
from .storage import StorageBackend, MemoryStorage, SQLiteStorage

__version__ = "0.1.0"

__all__ = [
    "ContextManager",
    "GapResult",
    "StorageBackend",
    "MemoryStorage",
    "SQLiteStorage",
    "__version__",
]
