"""
AI Engine Factory - Creates and configures AI Engine instances.
"""
import os
import logging
from typing import Dict, Any
from .core import AIEngine
import config as app_config

logger = logging.getLogger(__name__)


def create_engine(config_override: Dict[str, Any] = None) -> AIEngine:
    """
    Create and configure an AI Engine instance.
    
    Args:
        config_override: Optional configuration overrides
        
    Returns:
        Configured AIEngine instance
    """
    # Build configuration from app config and environment
    engine_config = {
        "llm_provider": os.getenv("LLM_PROVIDER", app_config.LLM_PROVIDER),
        "openai_api_key": os.getenv("OPENAI_API_KEY", app_config.OPENAI_API_KEY),
        "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY", app_config.ANTHROPIC_API_KEY),
        "openai_model": os.getenv("OPENAI_MODEL", app_config.OPENAI_MODEL),
        "anthropic_model": os.getenv("ANTHROPIC_MODEL", app_config.ANTHROPIC_MODEL),
        "graceful_degradation": True,
        "enable_caching": app_config.ENABLE_CACHING,
        "cache_ttl": app_config.CACHE_TTL,
        "max_rationale_time": app_config.MAX_RATIONALE_TIME,
        "max_clarification_time": app_config.MAX_CLARIFICATION_TIME,
        "max_refinement_time": app_config.MAX_REFINEMENT_TIME,
        "max_compliance_time": app_config.MAX_COMPLIANCE_TIME,
    }
    
    # Apply overrides
    if config_override:
        engine_config.update(config_override)
    
    # Create engine
    engine = AIEngine(engine_config)
    
    logger.info(f"AI Engine created with provider: {engine_config['llm_provider']}")
    
    return engine


# Global engine instance (lazy initialization)
_global_engine: AIEngine = None


def get_engine() -> AIEngine:
    """Get or create the global AI Engine instance."""
    global _global_engine
    if _global_engine is None:
        _global_engine = create_engine()
    return _global_engine


def reset_engine():
    """Reset the global engine instance (useful for testing)."""
    global _global_engine
    _global_engine = None

