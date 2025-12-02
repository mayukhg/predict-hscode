"""
AI Engine Core - Main orchestration engine for AI capabilities.
"""
import time
import logging
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
from enum import Enum

logger = logging.getLogger(__name__)


class EngineStatus(Enum):
    """Engine status enumeration."""
    INITIALIZING = "initializing"
    READY = "ready"
    ERROR = "error"
    DEGRADED = "degraded"


class AIEngine:
    """
    Main AI Engine that orchestrates all AI capabilities.
    Provides a unified interface for all AI operations.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the AI Engine.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.status = EngineStatus.INITIALIZING
        self.providers: Dict[str, Any] = {}
        self.plugins: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {
            "requests_total": 0,
            "requests_success": 0,
            "requests_failed": 0,
            "avg_response_time": 0.0
        }
        self._initialize()
    
    def _initialize(self):
        """Initialize providers and plugins."""
        try:
            # Initialize LLM provider
            provider_name = self.config.get("llm_provider", "mock")
            self.providers["llm"] = self._create_provider(provider_name)
            
            # Initialize plugins
            self._initialize_plugins()
            
            self.status = EngineStatus.READY
            logger.info("AI Engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize AI Engine: {e}")
            self.status = EngineStatus.ERROR
            raise
    
    def _create_provider(self, provider_name: str):
        """Create and return the appropriate LLM provider."""
        from .providers import (
            OpenAIProvider,
            AnthropicProvider,
            MockProvider
        )
        
        provider_map = {
            "openai": OpenAIProvider,
            "anthropic": AnthropicProvider,
            "mock": MockProvider
        }
        
        provider_class = provider_map.get(provider_name.lower(), MockProvider)
        return provider_class(self.config)
    
    def _initialize_plugins(self):
        """Initialize all AI capability plugins."""
        from .plugins import (
            RationalePlugin,
            ClarificationPlugin,
            RefinementPlugin,
            TranslationPlugin,
            CompliancePlugin
        )
        
        # Initialize plugins
        self.plugins["rationale"] = RationalePlugin(self.providers["llm"], self.config)
        self.plugins["clarification"] = ClarificationPlugin(self.providers["llm"], self.config)
        self.plugins["refinement"] = RefinementPlugin(self.providers["llm"], self.config)
        self.plugins["translation"] = TranslationPlugin(self.providers["llm"], self.config)
        self.plugins["compliance"] = CompliancePlugin(self.providers["llm"], self.config)
        
        logger.info(f"Initialized {len(self.plugins)} plugins")
    
    def execute(self, capability: str, **kwargs) -> Dict[str, Any]:
        """
        Execute an AI capability.
        
        Args:
            capability: Name of the capability to execute
            **kwargs: Arguments for the capability
            
        Returns:
            Result dictionary
        """
        if self.status == EngineStatus.ERROR:
            raise RuntimeError("AI Engine is in error state")
        
        start_time = time.time()
        self.metrics["requests_total"] += 1
        
        try:
            if capability not in self.plugins:
                raise ValueError(f"Unknown capability: {capability}")
            
            plugin = self.plugins[capability]
            result = plugin.execute(**kwargs)
            
            # Update metrics
            elapsed = time.time() - start_time
            self._update_metrics(elapsed, success=True)
            
            return {
                "success": True,
                "capability": capability,
                "result": result,
                "response_time": elapsed
            }
            
        except Exception as e:
            logger.error(f"Error executing capability {capability}: {e}")
            self._update_metrics(time.time() - start_time, success=False)
            
            # Graceful degradation
            if self.config.get("graceful_degradation", True):
                return {
                    "success": False,
                    "capability": capability,
                    "error": str(e),
                    "fallback": self._get_fallback_response(capability)
                }
            else:
                raise
    
    def _update_metrics(self, response_time: float, success: bool):
        """Update engine metrics."""
        if success:
            self.metrics["requests_success"] += 1
        else:
            self.metrics["requests_failed"] += 1
        
        # Update average response time (exponential moving average)
        alpha = 0.1
        self.metrics["avg_response_time"] = (
            alpha * response_time + (1 - alpha) * self.metrics["avg_response_time"]
        )
    
    def _get_fallback_response(self, capability: str) -> Dict[str, Any]:
        """Get fallback response when capability fails."""
        fallbacks = {
            "rationale": {"text": "Rationale generation temporarily unavailable."},
            "clarification": {"needs_clarification": False, "questions": []},
            "refinement": {"refined": "", "suggestions": []},
            "translation": {"translated": ""},
            "compliance": {"summary": "Compliance information temporarily unavailable."}
        }
        return fallbacks.get(capability, {})
    
    def get_status(self) -> Dict[str, Any]:
        """Get engine status and metrics."""
        return {
            "status": self.status.value,
            "providers": {
                name: provider.get_status() for name, provider in self.providers.items()
            },
            "plugins": list(self.plugins.keys()),
            "metrics": self.metrics.copy()
        }
    
    def health_check(self) -> bool:
        """Perform health check on the engine."""
        try:
            # Check provider health
            for provider in self.providers.values():
                if not provider.health_check():
                    self.status = EngineStatus.DEGRADED
                    return False
            
            self.status = EngineStatus.READY
            return True
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            self.status = EngineStatus.ERROR
            return False

