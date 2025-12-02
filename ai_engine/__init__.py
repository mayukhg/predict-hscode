"""
AI Engine - Unified interface for AI capabilities in HS Code prediction system.
"""

from .core import AIEngine
from .providers import LLMProvider, OpenAIProvider, AnthropicProvider, MockProvider
from .plugins import (
    RationalePlugin,
    ClarificationPlugin,
    RefinementPlugin,
    TranslationPlugin,
    CompliancePlugin
)

__all__ = [
    'AIEngine',
    'LLMProvider',
    'OpenAIProvider',
    'AnthropicProvider',
    'MockProvider',
    'RationalePlugin',
    'ClarificationPlugin',
    'RefinementPlugin',
    'TranslationPlugin',
    'CompliancePlugin'
]

__version__ = '1.0.0'

