"""
Agentic Memory Manager - FastAPI Backend
A smart memory system with a separate Memory Manager agent that provides relevant context to main agents.
"""

import os
import json
import asyncio
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from database import (
    init_db, store_memory, get_memory, query_memories,
    get_all_memories, get_memory_stats, delete_all_memories, get_db_context
)
from embeddings import MemoryEmbeddings
from memory_manager import MemoryManagerAgent
from seed_data import get_seed_memories

# Initialize database path
DB_PATH = "/data/.openclaw/workspace/projects/agentic-memory/memory.db"

# Global instances
embeddings_service: Optional[MemoryEmbeddings] = None
memory_agent: Optional[MemoryManagerAgent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown handler."""
    global embeddings_service, memory_agent
    
    # Startup
    init_db()
    embeddings_service = MemoryEmbeddings(DB_PATH)
    memory_agent = MemoryManagerAgent(DB_PATH, embeddings_service)
    
    yield
    
    # Shutdown
    pass


app = FastAPI(
    title="Agentic Memory Manager",
    description="Smart memory system with Memory Manager agent for AI context augmentation",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Request/Response Models ---

class StoreMemoryRequest(BaseModel):
    type: str  # SHORT_TERM, LONG_TERM, SYSTEM
    content: str
    tags: List[str] = []
    embedding: Optional[str] = None

class StoreMemoryResponse(BaseModel):
    id: str
    created: bool

class AugmentRequest(BaseModel):
    task: str
    error_message: str
    agent_attempts: str = ""
    context_limit: int = 2000

class AugmentResponse(BaseModel):
    gap_analysis: List[str]
    relevant_fragments: List[Dict[str, Any]]
    compressed_context: str

class QueryRequest(BaseModel):
    query: str
    limit: int = 10
    memory_type: Optional[str] = None


# --- API Endpoints ---

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "service": "Agentic Memory Manager",
        "version": "1.0.0"
    }

@app.get("/memory/stats")
async def get_stats():
    """Get memory counts by type."""
    stats = get_memory_stats()
    total = sum(stats.values())
    return {
        "short_term": stats.get("SHORT_TERM", 0),
        "long_term": stats.get("LONG_TERM", 0),
        "system": stats.get("SYSTEM", 0),
        "total": total
    }

@app.post("/memory/store", response_model=StoreMemoryResponse)
async def store(req: StoreMemoryRequest):
    """Store a new memory fragment."""
    if req.type not in ["SHORT_TERM", "LONG_TERM", "SYSTEM"]:
        raise HTTPException(status_code=400, detail="Invalid memory type")
    
    # Convert embedding string to bytes if provided
    emb_bytes = None
    if req.embedding:
        emb_bytes = req.embedding.encode()
    
    memory_id = store_memory(req.type, req.content, req.tags, emb_bytes)
    
    # Update embeddings index
    embeddings_service.add_memory(memory_id, req.content)
    
    return StoreMemoryResponse(id=memory_id, created=True)

@app.get("/memory/query")
async def query(query: str, limit: int = 10, memory_type: Optional[str] = None):
    """Query memories by semantic similarity."""
    results = query_memories(query, limit, memory_type)
    
    formatted = []
    for mem in results:
        formatted.append({
            "id": mem['id'],
            "type": mem['type'],
            "content": mem['content'],
            "tags": mem.get('tags', ''),
            "score": mem.get('relevance_score', 0),
            "access_count": mem.get('access_count', 0)
        })
    
    return {"results": formatted, "count": len(formatted)}

@app.get("/memory/browse")
async def browse(memory_type: Optional[str] = None):
    """Browse all memories, optionally filtered by type."""
    memories = get_all_memories(memory_type)
    
    formatted = []
    for mem in memories:
        tags_list = mem.get('tags', '').split(',') if mem.get('tags') else []
        formatted.append({
            "id": mem['id'],
            "type": mem['type'],
            "content": mem['content'][:200] + "..." if len(mem['content']) > 200 else mem['content'],
            "full_content": mem['content'],
            "tags": tags_list,
            "created_at": mem.get('created_at', ''),
            "access_count": mem.get('access_count', 0)
        })
    
    return {"memories": formatted, "count": len(formatted)}

@app.post("/memory/augment", response_model=AugmentResponse)
async def augment(req: AugmentRequest):
    """
    Main Memory Manager endpoint.
    Takes task + error + attempts, returns gap analysis + relevant context.
    """
    result = await memory_agent.augment(
        task=req.task,
        error_message=req.error_message,
        agent_attempts=req.agent_attempts,
        context_limit=req.context_limit
    )
    
    return AugmentResponse(**result)

@app.post("/memory/seed")
async def seed():
    """Populate database with demo seed data."""
    seeds = get_seed_memories()
    seeded = 0
    
    for seed in seeds:
        memory_id = store_memory(
            type=seed["type"],
            content=seed["content"],
            tags=seed["tags"]
        )
        embeddings_service.add_memory(memory_id, seed["content"])
        seeded += 1
    
    return {"seeded": seeded, "message": f"Seeded {seeded} memories"}

@app.post("/memory/clear")
async def clear():
    """Clear all memories (reset)."""
    delete_all_memories()
    # Rebuild empty index
    global embeddings_service, memory_agent
    embeddings_service = MemoryEmbeddings(DB_PATH)
    memory_agent = MemoryManagerAgent(DB_PATH, embeddings_service)
    
    return {"cleared": True, "message": "All memories cleared"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)