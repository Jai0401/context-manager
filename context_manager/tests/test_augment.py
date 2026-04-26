"""Integration tests for the augment() pipeline."""
import pytest
from context_manager import ContextManager, MemoryStorage


@pytest.fixture
def cm():
    """Fresh ContextManager with demo data seeded."""
    cm = ContextManager(storage=MemoryStorage())
    cm.seed_demo_data()
    return cm


@pytest.mark.asyncio
async def test_augment_returns_gapresult(cm):
    """Test that augment returns a GapResult with expected fields."""
    result = await cm.augment(
        task="Build a React login form",
        error_message="TypeError: map undefined",
        agent_attempts="users.map()",
    )
    assert hasattr(result, "gaps")
    assert hasattr(result, "relevant_memories")
    assert hasattr(result, "context")
    assert hasattr(result, "llm_used")
    assert hasattr(result, "total_found")
    # Should fall back to rule-based since no LLM configured
    assert isinstance(result.gaps, list)
    assert isinstance(result.context, str)


@pytest.mark.asyncio
async def test_augment_detects_gaps():
    """Test that augment detects relevant gaps."""
    cm = ContextManager(storage=MemoryStorage())
    cm.add_memory(
        "Fix for AsyncSession commit error: use await session.commit() in async context",
        "LONG_TERM",
        tags=["sqlalchemy", "async", "fix"],
    )
    cm.add_memory(
        "React useState initializes with empty array: const [items, setItems] = useState([])",
        "LONG_TERM",
        tags=["react", "hooks"],
    )

    result = await cm.augment(
        task="Build a React component",
        error_message="TypeError: map undefined",
        agent_attempts="users.map(u => u.name)",
    )
    assert len(result.gaps) > 0
    # The "map of undefined" error should trigger the array initialization gap
    assert any("initialize" in g.lower() or "undefined" in g.lower() or "empty" in g.lower() for g in result.gaps)


@pytest.mark.asyncio
async def test_augment_with_sqlite_storage(tmp_path):
    """Test augment works with SQLite storage."""
    from context_manager import SQLiteStorage

    db_path = str(tmp_path / "test_memory.db")
    storage = SQLiteStorage(db_path=db_path)
    cm = ContextManager(storage=storage)
    cm.add_memory("FastAPI SQLAlchemy async session handling", "LONG_TERM")
    cm.add_memory("React TypeScript props typing", "LONG_TERM")

    result = await cm.augment(
        task="Build FastAPI endpoint",
        error_message="AsyncSession has no attribute commit",
        agent_attempts="session.commit()",
    )
    assert result is not None
    assert len(result.gaps) > 0
    storage.clear()


@pytest.mark.asyncio
async def test_augment_context_limit():
    """Test that context is truncated when it exceeds limit."""
    cm = ContextManager(storage=MemoryStorage())
    cm.add_memory("Long content " * 200, "LONG_TERM")

    result = await cm.augment(
        task="Testing context truncation",
        error_message="some error",
        agent_attempts="",
        context_limit=100,
    )
    assert len(result.context) <= 120  # some room for truncation marker


@pytest.mark.asyncio
async def test_augment_no_memories():
    """Test augment with empty memory store."""
    cm = ContextManager(storage=MemoryStorage())
    result = await cm.augment(
        task="Build something",
        error_message="TypeError",
        agent_attempts="",
    )
    assert result.gaps is not None
    assert isinstance(result.context, str)
    assert "no relevant memories" in result.context.lower() or result.total_found == 0
