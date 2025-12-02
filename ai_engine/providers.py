"""
LLM Provider abstraction layer.
"""
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the provider."""
        self.config = config
        self.client = None
        self.name = self.__class__.__name__
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the provider client."""
        pass
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        """Generate text using the LLM."""
        pass
    
    @abstractmethod
    def health_check(self) -> bool:
        """Check if the provider is healthy."""
        pass
    
    def get_status(self) -> Dict[str, Any]:
        """Get provider status."""
        return {
            "name": self.name,
            "initialized": self.client is not None,
            "healthy": self.health_check()
        }


class OpenAIProvider(LLMProvider):
    """OpenAI LLM provider."""
    
    def initialize(self) -> bool:
        """Initialize OpenAI client."""
        try:
            from openai import OpenAI
            api_key = self.config.get("openai_api_key")
            if not api_key:
                logger.warning("OpenAI API key not provided")
                return False
            
            self.client = OpenAI(api_key=api_key)
            logger.info("OpenAI provider initialized")
            return True
            
        except ImportError:
            logger.warning("OpenAI package not installed")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI provider: {e}")
            return False
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        """Generate text using OpenAI."""
        if not self.client:
            if not self.initialize():
                raise RuntimeError("OpenAI provider not initialized")
        
        try:
            model = kwargs.get("model", self.config.get("openai_model", "gpt-4o-mini"))
            max_tokens = kwargs.get("max_tokens", 500)
            temperature = kwargs.get("temperature", 0.3)
            
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise
    
    def health_check(self) -> bool:
        """Check OpenAI provider health."""
        return self.client is not None


class AnthropicProvider(LLMProvider):
    """Anthropic (Claude) LLM provider."""
    
    def initialize(self) -> bool:
        """Initialize Anthropic client."""
        try:
            import anthropic
            api_key = self.config.get("anthropic_api_key")
            if not api_key:
                logger.warning("Anthropic API key not provided")
                return False
            
            self.client = anthropic.Anthropic(api_key=api_key)
            logger.info("Anthropic provider initialized")
            return True
            
        except ImportError:
            logger.warning("Anthropic package not installed")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize Anthropic provider: {e}")
            return False
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        """Generate text using Anthropic."""
        if not self.client:
            if not self.initialize():
                raise RuntimeError("Anthropic provider not initialized")
        
        try:
            model = kwargs.get("model", self.config.get("anthropic_model", "claude-3-haiku-20240307"))
            max_tokens = kwargs.get("max_tokens", 500)
            
            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system_prompt or "",
                messages=[{"role": "user", "content": prompt}]
            )
            
            return response.content[0].text.strip()
            
        except Exception as e:
            logger.error(f"Anthropic generation error: {e}")
            raise
    
    def health_check(self) -> bool:
        """Check Anthropic provider health."""
        return self.client is not None


class MockProvider(LLMProvider):
    """Mock provider for testing and fallback."""
    
    def initialize(self) -> bool:
        """Initialize mock provider (always succeeds)."""
        self.client = "mock"  # Placeholder
        logger.info("Mock provider initialized")
        return True
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        """Generate mock response."""
        # Simple mock responses based on prompt content
        prompt_lower = prompt.lower()
        
        if "rationale" in prompt_lower:
            return "This HS code was selected based on the product description matching the relevant heading criteria in the Harmonized System nomenclature."
        elif "clarify" in prompt_lower or "question" in prompt_lower:
            return '{"needs_clarification": true, "questions": ["What is the material composition?", "What is the intended use?"]}'
        elif "refine" in prompt_lower or "enhance" in prompt_lower:
            return '{"refined": "Enhanced description with required attributes", "suggestions": [{"field": "material", "reason": "Required for classification"}]}'
        elif "translate" in prompt_lower:
            return prompt  # Return as-is for translation
        elif "compliance" in prompt_lower:
            return "Compliance summary: Standard import requirements apply."
        else:
            return "Mock response for development and testing purposes."
    
    def health_check(self) -> bool:
        """Mock provider is always healthy."""
        return True

