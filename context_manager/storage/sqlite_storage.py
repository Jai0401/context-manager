"""
SQLite storage backend for persistent memory storage.
"""
import sqlite3
import uuid
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from contextlib import contextmanager

from .memory_storage import StorageBackend


def _get_default_db_path() -> str:
    """Get the default database path ~/.context_manager/memory.db"""
    home = Path.home()
    db_dir = home / ".context_manager"
    db_dir.mkdir(parents=True, exist_ok=True)
    return str(db_dir / "memory.db")


@contextmanager
def _get_db_connection(db_path: str):
    """Context manager for database connections."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


class SQLiteStorage(StorageBackend):
    """
    SQLite-backed persistent storage.
    Stores memories in ~/.context_manager/memory.db by default.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or _get_default_db_path()
        self._init_db()

    def _init_db(self) -> None:
        with _get_db_connection(self.db_path) as conn:
            c = conn.cursor()
            c.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    type TEXT NOT NULL CHECK(type IN ('SHORT_TERM', 'LONG_TERM', 'SYSTEM')),
                    content TEXT NOT NULL,
                    tags TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    access_count INTEGER DEFAULT 0,
                    embedding BLOB
                )
            """)
            c.execute("CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(type)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_memories_last_accessed ON memories(last_accessed)")

    def add(self, id: str, memory_type: str, content: str, tags: List[str], embedding: Optional[bytes] = None) -> None:
        tags_str = ",".join(tags) if tags else ""
        with _get_db_connection(self.db_path) as conn:
            c = conn.cursor()
            c.execute("""
                INSERT OR REPLACE INTO memories (id, type, content, tags, embedding)
                VALUES (?, ?, ?, ?, ?)
            """, (id, memory_type, content, tags_str, embedding))

    def get(self, id: str) -> Optional[Dict[str, Any]]:
        with _get_db_connection(self.db_path) as conn:
            c = conn.cursor()
            c.execute("SELECT * FROM memories WHERE id = ?", (id,))
            row = c.fetchone()
            if row:
                self.touch(id)
                return dict(row)
        return None

    def search(self, query: str, memory_type: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        with _get_db_connection(self.db_path) as conn:
            c = conn.cursor()
            keywords = query.lower().split()
            params: list[Any] = []
            conditions = []
            if memory_type:
                conditions.append("type = ?")
                params.append(memory_type)
            for kw in keywords:
                conditions.append("(LOWER(content) LIKE ? OR LOWER(tags) LIKE ?)")
                params.extend([f"%{kw}%", f"%{kw}%"])
            where = " AND ".join(conditions) if conditions else "1=1"
            sql = f"SELECT * FROM memories WHERE {where} ORDER BY access_count DESC, last_accessed DESC LIMIT ?"
            params.append(limit)
            c.execute(sql, params)
            rows = c.fetchall()
            results = [dict(row) for row in rows]
            for row in results:
                self.touch(row["id"])
            return results

    def get_all(self, memory_type: Optional[str] = None) -> List[Dict[str, Any]]:
        with _get_db_connection(self.db_path) as conn:
            c = conn.cursor()
            if memory_type:
                c.execute("SELECT * FROM memories WHERE type = ? ORDER BY created_at DESC", (memory_type,))
            else:
                c.execute("SELECT * FROM memories ORDER BY type, created_at DESC")
            return [dict(row) for row in c.fetchall()]

    def stats(self) -> Dict[str, int]:
        with _get_db_connection(self.db_path) as conn:
            c = conn.cursor()
            c.execute("SELECT type, COUNT(*) as count FROM memories GROUP BY type")
            stats = {"SHORT_TERM": 0, "LONG_TERM": 0, "SYSTEM": 0, "total": 0}
            for row in c.fetchall():
                stats[row["type"]] = row["count"]
                stats["total"] += row["count"]
            return stats

    def clear(self) -> None:
        with _get_db_connection(self.db_path) as conn:
            c = conn.cursor()
            c.execute("DELETE FROM memories")

    def touch(self, id: str) -> None:
        with _get_db_connection(self.db_path) as conn:
            c = conn.cursor()
            c.execute("""
                UPDATE memories
                SET last_accessed = CURRENT_TIMESTAMP, access_count = access_count + 1
                WHERE id = ?
            """, (id,))
