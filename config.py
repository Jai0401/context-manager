"""
LLM Provider Configurations
Supports: OpenAI, Anthropic, Ollama, LM Studio, Groq, MiniMax, DeepSeek, and any OpenAI-compatible API
"""
import os
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum

class LLMProvider(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    LM_STUDIO = "lm_studio"
    GROQ = "groq"
    MINIMAX = "minimax"
    DEEPSEEK = "deepseek"
    CUSTOM_OPENAI = "custom_openai"  # Any OpenAI-compatible endpoint

@dataclass
class LLMConfig:
    provider: str
    name: str
    api_key: Optional[str]
    base_url: str
    model: str
    max_tokens: int = 4096
    supports_system: bool = True
    supportsstreaming: bool = True

# Default configurations for known providers
PROVIDER_DEFAULTS: Dict[str, Dict] = {
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "supports_system": True,
    },
    "anthropic": {
        "name": "Anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "default_model": "claude-sonnet-4-20250514",
        "supports_system": True,
    },
    "ollama": {
        "name": "Ollama (Local)",
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.2",
        "supports_system": True,
    },
    "lm_studio": {
        "name": "LM Studio (Local)",
        "base_url": "http://localhost:1234/v1",
        "default_model": "llama3.2",
        "supports_system": True,
    },
    "groq": {
        "name": "Groq",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "supports_system": True,
    },
    "minimax": {
        "name": "MiniMax",
        "base_url": "https://api.minimaxi.chat/v1",
        "default_model": "MiniMax-M2.7",
        "supports_system": True,
    },
    "deepseek": {
        "name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "supports_system": True,
    },
    "custom_openai": {
        "name": "Custom OpenAI-Compatible",
        "base_url": "http://localhost:8080/v1",
        "default_model": "gpt-4o-mini",
        "supports_system": True,
    },
}

def get_llm_configs_from_env() -> List[Dict]:
    """Read LLM configurations from environment variables."""
    configs = []
    
    # Check for OPENAI_API_KEY
    if os.getenv("OPENAI_API_KEY"):
        configs.append({
            "provider": "openai",
            "api_key": os.getenv("OPENAI_API_KEY"),
            "model": os.getenv("OPENAI_MODEL", PROVIDER_DEFAULTS["openai"]["default_model"]),
        })
    
    # Check for ANTHROPIC_API_KEY
    if os.getenv("ANTHROPIC_API_KEY"):
        configs.append({
            "provider": "anthropic",
            "api_key": os.getenv("ANTHROPIC_API_KEY"),
            "model": os.getenv("ANTHROPIC_MODEL", PROVIDER_DEFAULTS["anthropic"]["default_model"]),
        })
    
    # Check for OLLAMA_BASE_URL (implies Ollama is running)
    if os.getenv("OLLAMA_BASE_URL"):
        configs.append({
            "provider": "ollama",
            "api_key": None,
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            "model": os.getenv("OLLAMA_MODEL", PROVIDER_DEFAULTS["ollama"]["default_model"]),
        })
    
    # Check for LM_STUDIO_BASE_URL
    if os.getenv("LM_STUDIO_BASE_URL"):
        configs.append({
            "provider": "lm_studio",
            "api_key": None,
            "base_url": os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
            "model": os.getenv("LM_STUDIO_MODEL", PROVIDER_DEFAULTS["lm_studio"]["default_model"]),
        })
    
    # Check for GROQ_API_KEY
    if os.getenv("GROQ_API_KEY"):
        configs.append({
            "provider": "groq",
            "api_key": os.getenv("GROQ_API_KEY"),
            "model": os.getenv("GROQ_MODEL", PROVIDER_DEFAULTS["groq"]["default_model"]),
        })
    
    # Check for MINIMAX_API_KEY
    if os.getenv("MINIMAX_API_KEY"):
        configs.append({
            "provider": "minimax",
            "api_key": os.getenv("MINIMAX_API_KEY"),
            "model": os.getenv("MINIMAX_MODEL", PROVIDER_DEFAULTS["minimax"]["default_model"]),
        })
    
    # Check for DEEPSEEK_API_KEY
    if os.getenv("DEEPSEEK_API_KEY"):
        configs.append({
            "provider": "deepseek",
            "api_key": os.getenv("DEEPSEEK_API_KEY"),
            "model": os.getenv("DEEPSEEK_MODEL", PROVIDER_DEFAULTS["deepseek"]["default_model"]),
        })
    
    # Check for custom OpenAI-compatible endpoint
    if os.getenv("CUSTOM_OPENAI_API_KEY") and os.getenv("CUSTOM_OPENAI_BASE_URL"):
        configs.append({
            "provider": "custom_openai",
            "api_key": os.getenv("CUSTOM_OPENAI_API_KEY"),
            "base_url": os.getenv("CUSTOM_OPENAI_BASE_URL"),
            "model": os.getenv("CUSTOM_OPENAI_MODEL", PROVIDER_DEFAULTS["custom_openai"]["default_model"]),
        })
    
    return configs

def get_default_config() -> Optional[Dict]:
    """Get the first available LLM config from environment."""
    configs = get_llm_configs_from_env()
    return configs[0] if configs else None
