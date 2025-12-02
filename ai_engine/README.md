# AI Engine

Unified AI Engine architecture for the HS Code prediction system.

## Overview

The AI Engine provides a modular, extensible architecture for managing all AI capabilities. It abstracts LLM providers, provides a plugin system for capabilities, and includes built-in metrics and health monitoring.

## Architecture

```
ai_engine/
├── __init__.py          # Package exports
├── core.py              # AIEngine main class
├── providers.py         # LLM provider abstraction
├── plugins.py           # AI capability plugins
├── factory.py           # Engine factory
└── README.md            # This file
```

## Quick Start

```python
from ai_engine.factory import get_engine

# Get the global engine instance
engine = get_engine()

# Execute a capability
result = engine.execute(
    "rationale",
    hscode="8471.30.00",
    description="portable computer",
    keywords=["portable", "computer"],
    confidence=0.95,
    chapter_notes="..."
)

if result["success"]:
    rationale = result["result"]["rationale"]
    print(rationale)
```

## Core Components

### AIEngine (`core.py`)

Main orchestration engine that manages providers and plugins.

**Key Methods:**
- `execute(capability, **kwargs)`: Execute an AI capability
- `get_status()`: Get engine status and metrics
- `health_check()`: Perform health check

### Providers (`providers.py`)

Abstract LLM provider interface with implementations:
- `OpenAIProvider`: OpenAI GPT models
- `AnthropicProvider`: Anthropic Claude models
- `MockProvider`: Mock provider for testing

### Plugins (`plugins.py`)

Individual AI capability plugins:
- `RationalePlugin`: Generate prediction rationales
- `ClarificationPlugin`: Detect ambiguity and generate questions
- `RefinementPlugin`: Enhance product descriptions
- `TranslationPlugin`: Multilingual translation
- `CompliancePlugin`: Generate compliance summaries

## Configuration

Configuration is loaded from:
1. Environment variables
2. `config.py` module
3. Runtime overrides

Key configuration options:
- `LLM_PROVIDER`: Provider to use (openai, anthropic, mock)
- `OPENAI_API_KEY`: OpenAI API key
- `ANTHROPIC_API_KEY`: Anthropic API key
- `OPENAI_MODEL`: OpenAI model name
- `ANTHROPIC_MODEL`: Anthropic model name

## Usage Examples

### Generate Rationale

```python
result = engine.execute(
    "rationale",
    hscode="8471.30.00",
    description="portable computer",
    keywords=["portable", "computer"],
    confidence=0.95,
    chapter_notes="..."
)
```

### Detect Ambiguity

```python
result = engine.execute(
    "clarification",
    description="plastic tubes"
)
```

### Refine Description

```python
result = engine.execute(
    "refinement",
    description="shirt",
    target_language="en"
)
```

### Translate Text

```python
result = engine.execute(
    "translation",
    text="cámara digital",
    source_lang="es",
    target_lang="en"
)
```

### Generate Compliance Summary

```python
result = engine.execute(
    "compliance",
    hscode="3004.90.90",
    destination="US",
    origin="CN"
)
```

## Response Format

All capabilities return a consistent format:

```python
{
    "success": bool,           # Whether execution succeeded
    "capability": str,         # Capability name
    "result": dict,            # Capability-specific result
    "response_time": float     # Execution time in seconds
}
```

## Error Handling

The engine provides graceful degradation:
- If a capability fails, returns `success: False` with error details
- Falls back to mock responses when providers are unavailable
- Never crashes the application

## Metrics

The engine tracks:
- Total requests
- Success/failure counts
- Average response time
- Per-capability metrics

Access via `engine.get_status()`.

## Health Checks

```python
# Check engine health
is_healthy = engine.health_check()

# Get detailed status
status = engine.get_status()
```

## Adding New Plugins

1. Create a new plugin class inheriting from `BasePlugin`:

```python
class MyPlugin(BasePlugin):
    def execute(self, **kwargs) -> Dict[str, Any]:
        # Your implementation
        return {"result": "..."}
```

2. Register in `core.py` `_initialize_plugins()`:

```python
self.plugins["my_capability"] = MyPlugin(self.providers["llm"], self.config)
```

## Adding New Providers

1. Create a new provider class inheriting from `LLMProvider`:

```python
class MyProvider(LLMProvider):
    def initialize(self) -> bool:
        # Initialize your provider
        return True
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        # Generate response
        return "response"
    
    def health_check(self) -> bool:
        return self.client is not None
```

2. Register in `core.py` `_create_provider()`:

```python
provider_map = {
    "my_provider": MyProvider,
    ...
}
```

## Testing

Use the MockProvider for testing:

```python
from ai_engine.factory import create_engine

engine = create_engine({
    "llm_provider": "mock"
})

# Test your code without API calls
result = engine.execute("rationale", ...)
```

## Performance

- Engine initialization: <2 seconds
- Execution overhead: <100ms over direct LLM calls
- Metrics collection: <1ms per request

## Best Practices

1. **Use Factory**: Always use `get_engine()` or `create_engine()` instead of instantiating directly
2. **Check Success**: Always check `result["success"]` before using results
3. **Handle Errors**: Implement fallback logic for failed capabilities
4. **Monitor Metrics**: Regularly check `get_status()` for health
5. **Cache Results**: Implement caching for expensive operations

## Migration from GenAI Service

See `AI_ENGINE_PRD.md` for migration guide from the old `genai_service` module.

## License

Same as main project.

