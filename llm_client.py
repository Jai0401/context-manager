"""
LLM Client — Unified interface for multiple LLM providers.
Handles all major LLM APIs with a consistent interface.
"""
import os
import httpx
from typing import Optional, List, Dict, Any
import config

class LLMClient:
    """Unified LLM client supporting multiple providers."""
    
    def __init__(self, provider: str, api_key: Optional[str], base_url: str, model: str, max_tokens: int = 4096):
        self.provider = provider
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
    
    async def complete(self, prompt: str, system: Optional[str] = None, temperature: float = 0.3) -> str:
        """
        Send a completion request to the LLM.
        Returns the text response.
        """
        if self.provider == "anthropic":
            return await self._anthropic_complete(prompt, system, temperature)
        elif self.provider in ["openai", "custom_openai", "groq", "deepseek", "ollama", "lm_studio", "minimax"]:
            return await self._openai_complete(prompt, system, temperature)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    async def _anthropic_complete(self, prompt: str, system: Optional[str], temperature: float) -> str:
        """Anthropic API (Claude)."""
        headers = {
            "x-api-key": self.api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        
        messages = []
        if system:
            messages.append({"role": "user", "content": f"[System]: {system}\n\n[User]: {prompt}"})
        else:
            messages.append({"role": "user", "content": prompt})
        
        body = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "temperature": temperature,
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/messages",
                headers=headers,
                json=body
            )
            response.raise_for_status()
            data = response.json()
            return data["content"][0]["text"]
    
    async def _openai_complete(self, prompt: str, system: Optional[str], temperature: float) -> str:
        """OpenAI-compatible API (OpenAI, Groq, DeepSeek, Ollama, LM Studio, MiniMax)."""
        headers = {
            "Authorization": f"Bearer {self.api_key or 'dummy'}",
            "Content-Type": "application/json",
        }
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": temperature,
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=body
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]


def create_llm_client(provider: Optional[str] = None) -> Optional[LLMClient]:
    """
    Create an LLM client from config.
    If provider is specified, use that. Otherwise try environment variables.
    """
    configs = config.get_llm_configs_from_env()
    
    if not configs:
        return None
    
    # Use specified provider or first available
    target = provider
    for c in configs:
        if target is None or c["provider"] == target:
            defaults = config.PROVIDER_DEFAULTS.get(c["provider"], {})
            return LLMClient(
                provider=c["provider"],
                api_key=c.get("api_key"),
                base_url=c.get("base_url", defaults.get("base_url", "")),
                model=c.get("model", defaults.get("default_model", "")),
            )
    
    return None


# Gap detection prompt templates
GAP_DETECTION_SYSTEM = """You are a senior software engineer analyzing why an AI agent failed at a coding task. Your job is to identify the SPECIFIC knowledge gaps that caused the failure.

Be precise and actionable. Think about what the agent should have known to succeed."""

GAP_DETECTION_PROMPT = """Task: {task}

Error/Problem: {error}

What the agent tried: {attempts}

Analyze this failure and identify 3-5 specific knowledge gaps.
For each gap, provide:
- What information was missing
- Why it matters for this task
- A brief hint to resolve it

Format your response as a numbered list. Be specific, not generic.
Example format:
1. [Gap]: [Specific missing knowledge] — [Why it matters] — [Hint]
2. ..."""

# Context compression prompt
COMPRESSION_SYSTEM = """You are a technical context compiler. Given a task error and relevant memories, synthesize a focused, actionable response."""

COMPRESSION_PROMPT = """Task: {task}
Error: {error}

Relevant memories/past experiences:
{memories}

Generate a focused response with:
1. The most relevant memory for this situation
2. Key patterns from past work that apply
3. A concrete suggestion for what to try next

Keep it concise — the agent needs actionable insight, not an essay."""


# Broader fallback gap detection
FALLBACK_GAPS = {
    # Language/framework patterns
    "react": ["React component patterns and state initialization", "React hooks lifecycle (useState, useEffect)", "TypeScript types for component props/state"],
    "javascript": ["JavaScript async/await patterns", "DOM manipulation and event handling", "ES6+ syntax and array methods"],
    "typescript": ["TypeScript interfaces and types", "Generic types and utility types", "Type narrowing for null checks"],
    "python": ["Python async/await patterns", "List comprehensions and generators", "Type hints and PEP484"],
    "fastapi": ["FastAPI dependency injection", "Async SQLAlchemy sessions", "Pydantic request/response models"],
    "django": ["Django ORM patterns", "Class-based vs function-based views", "Django REST Framework serializers"],
    "node": ["Express.js middleware patterns", "Node.js event loop basics", "npm dependency management"],
    
    # Error types
    "typeerror": ["Type checking and type guards", "Null/undefined handling", "Interface vs implementation types"],
    "syntaxerror": ["Language syntax rules", "Common typos and missing punctuation", "ES module vs CommonJS"],
    "attributeerror": ["Object property existence checks", "Class method definitions", "Module exports"],
    "importerror": ["Python import paths", "Module vs package differences", "Virtual environment activation"],
    "connection refused": ["Network connection troubleshooting", "Service startup verification", "Port conflicts and firewall rules"],
    "timeout": ["Async operation timeouts", "Connection pool exhaustion", "Network latency considerations"],
    "permission denied": ["File system permissions", "Environment variable access", "API key scopes"],
    "unauthorized": ["Authentication vs authorization", "JWT token handling", "Session management"],
    "not found": ["REST API endpoint patterns", "404 vs other error codes", "Route parameter handling"],
    "undefined": ["JavaScript undefined vs null", "Default parameter values", "Optional chaining patterns"],
    "null": ["Null safety patterns", "Maybe/Optional types", "Default value assignment"],
    "map of undefined": ["Array map on potentially undefined values", "Default empty array initialization", "Optional chaining before array methods"],
    "404": ["RESTful routing conventions", "Dynamic route parameters", "API versioning"],
    
    # System design
    "system design": ["Load balancing strategies", "Database sharding and replication", "Caching strategies (Redis, CDN)", "Message queues for async processing"],
    "scalability": ["Horizontal vs vertical scaling", "Stateless service design", "Connection pooling"],
    "database": ["SQL vs NoSQL tradeoffs", "Indexing strategies", "Query optimization", "Connection pooling"],
    "cache": ["Cache invalidation strategies", "Redis data structures", "CDN for static assets"],
    "api": ["RESTful API design", "GraphQL vs REST", "API versioning", "Rate limiting"],
    "microservices": ["Service discovery", "Inter-service communication", "Circuit breakers", "Event-driven architecture"],
    
    # DevOps/infra
    "docker": ["Dockerfile best practices", "Multi-stage builds", "Container networking"],
    "kubernetes": ["Pod scheduling", "Service types (ClusterIP, NodePort, LoadBalancer)", "ConfigMaps and Secrets"],
    "git": ["Branch management", "Merge vs rebase", "Git workflow strategies"],
    "deployment": ["CI/CD pipelines", "Blue-green deployments", "Rollback strategies"],
    "aws": ["IAM roles and policies", "VPC networking", "Lambda best practices", "S3 bucket policies"],
    "linux": ["Shell scripting", "Process management", "Log analysis with grep/awk"],
    
    # AI/ML
    "machine learning": ["Feature engineering", "Train/test splits", "Overfitting vs underfitting", "Model evaluation metrics"],
    "llm": ["Prompt engineering", "Context window management", "Token budgeting", "RAG patterns"],
    "rag": ["Vector embeddings", "Chunking strategies", "Hybrid search (dense + sparse)", "Reranking"],
    
    # General patterns
    "async": ["Async/await best practices", "Promise.all for parallel tasks", "Error handling in async code"],
    "error handling": ["Try/catch patterns", "Custom error classes", "Graceful degradation"],
    "testing": ["Unit vs integration tests", "Mocking dependencies", "Test coverage patterns"],
    "security": ["Input validation", "SQL injection prevention", "XSS protection", "HTTPS everywhere"],
    "performance": ["Profiling and benchmarking", "Lazy loading", "Memoization", "Bundle size optimization"],
}


def detect_gaps_fallback(task: str, error: str, attempts: str) -> List[str]:
    """Rule-based gap detection — broad coverage."""
    combined = f"{task} {error} {attempts}".lower()
    gaps = []
    seen_categories = set()
    
    for keyword, category_gaps in FALLBACK_GAPS.items():
        if keyword in combined:
            for gap in category_gaps:
                if gap not in seen_categories:
                    gaps.append(gap)
                    seen_categories.add(gap)
    
    # If nothing matched, generate generic gaps based on error type
    if not gaps:
        if any(x in combined for x in ["undefined", "null", "map of"]):
            gaps.extend([
                "Check all variables are initialized before use",
                "Add null/undefined checks with optional chaining or defaults",
                "Verify API responses have expected structure"
            ])
        elif any(x in combined for x in ["error", "fail", "exception"]):
            gaps.extend([
                "Review error stack trace for root cause",
                "Check recent code changes that may have introduced the error",
                "Add proper error handling with try/catch"
            ])
        else:
            gaps.extend([
                "Review task requirements and constraints",
                "Check documentation for the framework/language being used",
                "Verify all dependencies are properly installed"
            ])
    
    return gaps[:5]
