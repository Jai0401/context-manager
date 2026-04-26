"""
LLM Provider Configurations.
Auto-detects available providers from environment variables.
Supports: OpenAI, Anthropic, Ollama, LM Studio, Groq, MiniMax, DeepSeek.
"""
import os
from typing import Dict, List, Optional
from dataclasses import dataclass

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
}


def get_llm_configs_from_env() -> List[Dict]:
    """Read all available LLM configurations from environment variables."""
    configs = []

    # OpenAI
    if os.getenv("OPENAI_API_KEY"):
        configs.append({
            "provider": "openai",
            "api_key": os.getenv("OPENAI_API_KEY"),
            "model": os.getenv("OPENAI_MODEL", PROVIDER_DEFAULTS["openai"]["default_model"]),
        })

    # Anthropic
    if os.getenv("ANTHROPIC_API_KEY"):
        configs.append({
            "provider": "anthropic",
            "api_key": os.getenv("ANTHROPIC_API_KEY"),
            "model": os.getenv("ANTHROPIC_MODEL", PROVIDER_DEFAULTS["anthropic"]["default_model"]),
        })

    # Ollama
    if os.getenv("OLLAMA_BASE_URL"):
        configs.append({
            "provider": "ollama",
            "api_key": None,
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            "model": os.getenv("OLLAMA_MODEL", PROVIDER_DEFAULTS["ollama"]["default_model"]),
        })

    # LM Studio
    if os.getenv("LM_STUDIO_BASE_URL"):
        configs.append({
            "provider": "lm_studio",
            "api_key": None,
            "base_url": os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1"),
            "model": os.getenv("LM_STUDIO_MODEL", PROVIDER_DEFAULTS["lm_studio"]["default_model"]),
        })

    # Groq
    if os.getenv("GROQ_API_KEY"):
        configs.append({
            "provider": "groq",
            "api_key": os.getenv("GROQ_API_KEY"),
            "model": os.getenv("GROQ_MODEL", PROVIDER_DEFAULTS["groq"]["default_model"]),
        })

    # MiniMax
    if os.getenv("MINIMAX_API_KEY"):
        configs.append({
            "provider": "minimax",
            "api_key": os.getenv("MINIMAX_API_KEY"),
            "model": os.getenv("MINIMAX_MODEL", PROVIDER_DEFAULTS["minimax"]["default_model"]),
        })

    # DeepSeek
    if os.getenv("DEEPSEEK_API_KEY"):
        configs.append({
            "provider": "deepseek",
            "api_key": os.getenv("DEEPSEEK_API_KEY"),
            "model": os.getenv("DEEPSEEK_MODEL", PROVIDER_DEFAULTS["deepseek"]["default_model"]),
        })

    return configs


def get_default_config() -> Optional[Dict]:
    """Get the first available LLM config from environment."""
    configs = get_llm_configs_from_env()
    return configs[0] if configs else None
