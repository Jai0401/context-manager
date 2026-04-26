"""
Database module for Agentic Memory Manager.
SQLite with three tables: short_term_memory, long_term_memory, system_context
"""

import sqlite3
import uuid
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple
from contextlib import contextmanager

DATABASE_PATH = "/data/.openclaw/workspace/projects/agentic-memory/memory.db"

def get_db():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

@contextmanager
def get_db_context():
    conn = get_db()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def init_db():
    """Initialize the database with required tables."""
    with get_db_context() as conn:
        c = conn.cursor()
        
        # Main memories table with type field
        c.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL CHECK(type IN ('SHORT_TERM', 'LONG_TERM', 'SYSTEM')),
                content TEXT NOT NULL,
                embedding BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                access_count INTEGER DEFAULT 0,
                tags TEXT
            )
        """)
        
        # Create indexes
        c.execute("CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(type)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_memories_last_accessed ON memories(last_accessed)")
        
        conn.commit()

def store_memory(type: str, content: str, tags: List[str], embedding: Optional[bytes] = None) -> str:
    """Store a memory fragment and return its ID."""
    memory_id = str(uuid.uuid4())
    tags_str = ",".join(tags) if tags else ""
    
    with get_db_context() as conn:
        c = conn.cursor()
        c.execute("""
            INSERT INTO memories (id, type, content, embedding, tags)
            VALUES (?, ?, ?, ?, ?)
        """, (memory_id, type, content, embedding, tags_str))
    
    return memory_id

def get_memory(id: str) -> Optional[Dict[str, Any]]:
    """Get a single memory by ID."""
    with get_db_context() as conn:
        c = conn.cursor()
        c.execute("SELECT * FROM memories WHERE id = ?", (id,))
        row = c.fetchone()
        
        if row:
            # Update last accessed
            c.execute("""
                UPDATE memories 
                SET last_accessed = CURRENT_TIMESTAMP, access_count = access_count + 1
                WHERE id = ?
            """, (id,))
            return dict(row)
    return None

def query_memories(query: str, limit: int = 10, memory_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """Query memories by content similarity (basic LIKE search + keyword matching)."""
    with get_db_context() as conn:
        c = conn.cursor()
        
        base_query = "SELECT * FROM memories WHERE 1=1"
        params = []
        
        if memory_type:
            base_query += " AND type = ?"
            params.append(memory_type)
        
        # Simple keyword matching - split query into words
        keywords = query.lower().split()
        if keywords:
            # Add OR conditions for each keyword in content or tags
            conditions = []
            for kw in keywords:
                conditions.append("(LOWER(content) LIKE ? OR LOWER(tags) LIKE ?)")
                params.extend([f"%{kw}%", f"%{kw}%"])
            if conditions:
                base_query += " AND (" + " OR ".join(conditions) + ")"
        
        base_query += " ORDER BY access_count DESC, last_accessed DESC LIMIT ?"
        params.append(limit)
        
        c.execute(base_query, params)
        rows = c.fetchall()
        
        results = []
        for row in rows:
            # Update last accessed
            c.execute("""
                UPDATE memories 
                SET last_accessed = CURRENT_TIMESTAMP, access_count = access_count + 1
                WHERE id = ?
            """, (row['id'],))
            results.append(dict(row))
        
        return results

def get_all_memories(memory_type: Optional[str] = None) -> List[Dict[str, Any]]:
    """Get all memories, optionally filtered by type."""
    with get_db_context() as conn:
        c = conn.cursor()
        
        if memory_type:
            c.execute("SELECT * FROM memories WHERE type = ? ORDER BY created_at DESC", (memory_type,))
        else:
            c.execute("SELECT * FROM memories ORDER BY type, created_at DESC")
        
        return [dict(row) for row in c.fetchall()]

def get_memory_stats() -> Dict[str, int]:
    """Get count of memories by type."""
    with get_db_context() as conn:
        c = conn.cursor()
        c.execute("""
            SELECT type, COUNT(*) as count 
            FROM memories 
            GROUP BY type
        """)
        stats = {"SHORT_TERM": 0, "LONG_TERM": 0, "SYSTEM": 0}
        for row in c.fetchall():
            stats[row['type']] = row['count']
        return stats

def delete_all_memories():
    """Clear all memories (for demo/reset)."""
    with get_db_context() as conn:
        c = conn.cursor()
        c.execute("DELETE FROM memories")
        conn.commit()
    return True

def cleanup_short_term(days: int = 1):
    """Remove short-term memories older than specified days."""
    with get_db_context() as conn:
        c = conn.cursor()
        cutoff = datetime.now() - timedelta(days=days)
        c.execute("""
            DELETE FROM memories 
            WHERE type = 'SHORT_TERM' AND created_at < ?
        """, (cutoff,))
        conn.commit()
    return True