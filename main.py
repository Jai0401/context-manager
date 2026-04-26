"""
Agentic Memory Manager - FastAPI Backend
A smart memory system with a separate Memory Manager agent that provides relevant context to main agents.
Multi-LLM support: OpenAI, Anthropic, Groq, Ollama, LM Studio, MiniMax, DeepSeek, Custom
"""

import os
import json
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from database import (
    init_db, store_memory, get_memory, query_memories,
    get_all_memories, get_memory_stats, delete_all_memories
)
from embeddings import MemoryEmbeddings
from memory_manager import MemoryManagerAgent
from seed_data import get_seed_memories
import config

# Database
DB_PATH = "/data/.openclaw/workspace/projects/agentic-memory/memory.db"

# Global instances
embeddings_service: Optional[MemoryEmbeddings] = None
memory_agent: Optional[MemoryManagerAgent] = None

# Startup
init_db()

def create_agent():
    global embeddings_service, memory_agent
    embeddings_service = MemoryEmbeddings(DB_PATH)
    memory_agent = MemoryManagerAgent(DB_PATH, embeddings_service)

create_agent()

app = FastAPI(title="Agentic Memory Manager", version="1.0.0")

# CORS
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# --- Models ---

class StoreMemoryRequest(BaseModel):
    type: str
    content: str
    tags: list[str] = []

class QueryRequest(BaseModel):
    query: str
    limit: int = 10
    memory_type: Optional[str] = None

class AugmentRequest(BaseModel):
    task: str
    error_message: str
    agent_attempts: str = ""
    context_limit: int = 2000

class LLMConfigRequest(BaseModel):
    provider: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: str

# --- Endpoints ---

@app.get("/")
async def root():
    return {"status": "running", "service": "Agentic Memory Manager", "version": "1.0.0"}

@app.get("/memory/stats")
async def get_stats():
    stats = get_memory_stats()
    return {k: stats.get(k, 0) for k in ["short_term", "long_term", "system"]} | {"total": sum(stats.values())}

@app.post("/memory/store")
async def store(req: StoreMemoryRequest):
    if req.type not in ["SHORT_TERM", "LONG_TERM", "SYSTEM"]:
        raise HTTPException(400, "Invalid type")
    
    memory_id = store_memory(req.type, req.content, req.tags)
    embeddings_service.add_memory(memory_id, req.content)
    return {"id": memory_id, "created": True}

@app.get("/memory/query")
async def query(query: str, limit: int = 10, memory_type: Optional[str] = None):
    results = query_memories(query, limit, memory_type)
    return {"results": results, "count": len(results)}

@app.get("/memory/browse")
async def browse(memory_type: Optional[str] = None):
    memories = get_all_memories(memory_type)
    return {
        "memories": [{
            "id": m['id'], "type": m['type'],
            "content": m['content'][:200] + "..." if len(m['content']) > 200 else m['content'],
            "full_content": m['content'],
            "tags": m.get('tags', '').split(',') if m.get('tags') else [],
            "created_at": m.get('created_at', ''),
            "access_count": m.get('access_count', 0)
        } for m in memories],
        "count": len(memories)
    }

@app.post("/memory/augment")
async def augment(req: AugmentRequest):
    result = await memory_agent.augment(req.task, req.error_message, req.agent_attempts, req.context_limit)
    return result

@app.post("/memory/seed")
async def seed():
    seeds = get_seed_memories()
    for seed in seeds:
        memory_id = store_memory(seed["type"], seed["content"], seed["tags"])
        embeddings_service.add_memory(memory_id, seed["content"])
    return {"seeded": len(seeds)}

@app.post("/memory/clear")
async def clear():
    delete_all_memories()
    create_agent()
    return {"cleared": True}

# LLM Management Endpoints

@app.get("/llm/providers")
async def list_providers():
    """List all available LLM providers from environment."""
    configs = config.get_llm_configs_from_env()
    available = [c["provider"] for c in configs]
    
    all_providers = []
    for provider_id, defaults in config.PROVIDER_DEFAULTS.items():
        all_providers.append({
            "id": provider_id,
            "name": defaults["name"],
            "available": provider_id in available,
            "default_model": defaults["default_model"],
            "base_url": defaults["base_url"],
        })
    
    return {"providers": all_providers, "available": available}

@app.post("/llm/configure")
async def configure_llm(req: LLMConfigRequest):
    """Configure a custom LLM provider."""
    from llm_client import LLMClient
    
    defaults = config.PROVIDER_DEFAULTS.get(req.provider, {})
    
    llm = LLMClient(
        provider=req.provider,
        api_key=req.api_key,
        base_url=req.base_url or defaults.get("base_url", ""),
        model=req.model,
    )
    
    # Test the connection
    try:
        test = await llm.complete("Hello", system=None, temperature=0.1)
        memory_agent.llm = llm
        memory_agent.use_llm = True
        return {"success": True, "message": f"Connected to {req.provider}", "test_response": test[:100]}
    except Exception as e:
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8090")))