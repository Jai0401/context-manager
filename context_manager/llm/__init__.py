"""LLM module for context_manager."""
from .config import get_llm_configs_from_env, get_default_config, PROVIDER_DEFAULTS
from .client import (
    LLMClient,
    create_llm_client,
    detect_gaps_fallback,
    GAP_DETECTION_SYSTEM,
    GAP_DETECTION_PROMPT,
    COMPRESSION_SYSTEM,
    COMPRESSION_PROMPT,
    FALLBACK_GAPS,
)

__all__ = [
    "get_llm_configs_from_env",
    "get_default_config",
    "PROVIDER_DEFAULTS",
    "LLMClient",
    "create_llm_client",
    "detect_gaps_fallback",
    "GAP_DETECTION_SYSTEM",
    "GAP_DETECTION_PROMPT",
    "COMPRESSION_SYSTEM",
    "COMPRESSION_PROMPT",
    "FALLBACK_GAPS",
]
