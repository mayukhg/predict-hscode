"""
Configuration settings for the GenAI-enhanced HS Code prediction system.
"""
import os
from typing import Optional

# LLM Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")  # openai, anthropic, or local
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # Using mini for cost efficiency
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")
LOCAL_MODEL_URL = os.getenv("LOCAL_MODEL_URL", "http://localhost:11434/api/generate")  # Ollama default

# Performance Settings
MAX_RATIONALE_TIME = 3.0  # seconds
MAX_CLARIFICATION_TIME = 2.0  # seconds
MAX_REFINEMENT_TIME = 2.0  # seconds
MAX_COMPLIANCE_TIME = 5.0  # seconds

# Caching Configuration
ENABLE_CACHING = os.getenv("ENABLE_CACHING", "true").lower() == "true"
CACHE_TTL = int(os.getenv("CACHE_TTL", "3600"))  # 1 hour in seconds
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "10000"))

# Session Configuration
SESSION_TIMEOUT = int(os.getenv("SESSION_TIMEOUT", "900"))  # 15 minutes in seconds
MAX_SESSION_SIZE = int(os.getenv("MAX_SESSION_SIZE", "1000"))

# RAG Configuration
VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "data/vector_db")
COMPLIANCE_DATA_PATH = os.getenv("COMPLIANCE_DATA_PATH", "data/compliance")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

# Monitoring Configuration
MONITORING_ENABLED = os.getenv("MONITORING_ENABLED", "true").lower() == "true"
MONITORING_INTERVAL = int(os.getenv("MONITORING_INTERVAL", "86400"))  # 24 hours in seconds
WCO_FEED_URL = os.getenv("WCO_FEED_URL", "https://www.wcoomd.org/en/topics/nomenclature/instrument-and-tools/hs-nomenclature-2022-edition/hs-nomenclature-2022-edition.aspx")

# Supported Languages
SUPPORTED_LANGUAGES = [
    "en", "es", "zh", "zh-TW", "fr", "de", "ja", "pt", "ar"
]

# Default Settings
DEFAULT_TOP_N = 3
DEFAULT_DESTINATION_COUNTRY = "US"
DEFAULT_LANGUAGE = "en"

# API Configuration
API_RATE_LIMIT = int(os.getenv("API_RATE_LIMIT", "100"))  # requests per minute
API_KEY_REQUIRED = os.getenv("API_KEY_REQUIRED", "false").lower() == "true"

