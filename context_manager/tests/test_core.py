"""Basic tests for ContextManager."""
import pytest
from context_manager import ContextManager, MemoryStorage, SQLiteStorage


def test_in_memory_storage():
    """Test ContextManager with in-memory storage."""
    cm = ContextManager(storage=MemoryStorage())
    stats = cm.stats()
    assert stats["total"] == 0
    assert stats["SHORT_TERM"] == 0


def test_add_memory():
    """Test adding a memory."""
    cm = ContextManager(storage=MemoryStorage())
    mem_id = cm.add_memory("Test content", "LONG_TERM", tags=["test"])
    assert mem_id is not None
    assert len(mem_id) == 36  # UUID


def test_add_memory_invalid_type():
    """Test that invalid memory type raises ValueError."""
    cm = ContextManager(storage=MemoryStorage())
    with pytest.raises(ValueError):
        cm.add_memory("content", "INVALID")


def test_stats():
    """Test stats returns proper counts."""
    cm = ContextManager(storage=MemoryStorage())
    cm.add_memory("Memory 1", "SHORT_TERM")
    cm.add_memory("Memory 2", "LONG_TERM")
    cm.add_memory("Memory 3", "SYSTEM")
    stats = cm.stats()
    assert stats["SHORT_TERM"] == 1
    assert stats["LONG_TERM"] == 1
    assert stats["SYSTEM"] == 1
    assert stats["total"] == 3


def test_query():
    """Test semantic query of memories."""
    cm = ContextManager(storage=MemoryStorage())
    cm.add_memory("Python async programming with asyncio", "LONG_TERM", tags=["python", "async"])
    cm.add_memory("React useState and useEffect hooks", "LONG_TERM", tags=["react", "hooks"])
    cm.add_memory("FastAPI dependency injection", "LONG_TERM", tags=["fastapi", "di"])

    results = cm.query("python asyncio", limit=5)
    assert len(results) >= 1
    assert "python" in results[0]["content"].lower()


def test_seed_demo_data():
    """Test seeding demo memories."""
    cm = ContextManager(storage=MemoryStorage())
    count = cm.seed_demo_data()
    assert count == 13
    stats = cm.stats()
    assert stats["total"] == 13


def test_clear():
    """Test clearing all memories."""
    cm = ContextManager(storage=MemoryStorage())
    cm.add_memory("Memory 1", "LONG_TERM")
    cm.add_memory("Memory 2", "SHORT_TERM")
    assert cm.stats()["total"] == 2
    cm.clear()
    assert cm.stats()["total"] == 0
