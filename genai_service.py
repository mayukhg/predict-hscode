"""
GenAI service for rationale generation, clarification, and description refinement.
"""
import time
import hashlib
import json
from typing import List, Dict, Optional, Tuple
from functools import lru_cache
import config

# Try to import OpenAI, fallback gracefully if not available
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

# Try to import Anthropic, fallback gracefully if not available
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    anthropic = None


class GenAIService:
    """Service for GenAI operations including rationale generation, clarification, and refinement."""
    
    def __init__(self):
        """Initialize the GenAI service with appropriate LLM client."""
        self.client = None
        self.provider = config.LLM_PROVIDER
        self._initialize_client()
        self.cache = {}  # Simple in-memory cache
        
    def _initialize_client(self):
        """Initialize the LLM client based on configuration."""
        if self.provider == "openai":
            if not OPENAI_AVAILABLE:
                print("Warning: openai package not installed. GenAI features will use mock responses.")
                self.client = None
            elif not config.OPENAI_API_KEY:
                print("Warning: OPENAI_API_KEY not set. GenAI features will use mock responses.")
                self.client = None
            else:
                self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        elif self.provider == "anthropic":
            if not ANTHROPIC_AVAILABLE:
                print("Warning: anthropic package not installed. GenAI features will use mock responses.")
                self.client = None
            elif not config.ANTHROPIC_API_KEY:
                print("Warning: ANTHROPIC_API_KEY not set. GenAI features will use mock responses.")
                self.client = None
            else:
                self.client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        else:
            # Local/fallback mode
            self.client = None
    
    def _get_cache_key(self, prompt: str, context: Dict = None) -> str:
        """Generate a cache key for the given prompt and context."""
        cache_data = {"prompt": prompt, "context": context or {}}
        cache_str = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_str.encode()).hexdigest()
    
    def _call_llm(self, prompt: str, system_prompt: str = None, max_tokens: int = 500) -> str:
        """Call the LLM with the given prompt."""
        if not self.client:
            # Return mock response for development/testing
            return self._get_mock_response(prompt)
        
        try:
            if self.provider == "openai":
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                response = self.client.chat.completions.create(
                    model=config.OPENAI_MODEL,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=0.3
                )
                return response.choices[0].message.content.strip()
            
            elif self.provider == "anthropic":
                messages = [{"role": "user", "content": prompt}]
                response = self.client.messages.create(
                    model=config.ANTHROPIC_MODEL,
                    max_tokens=max_tokens,
                    system=system_prompt or "",
                    messages=messages
                )
                return response.content[0].text.strip()
        
        except Exception as e:
            print(f"Error calling LLM: {e}")
            return self._get_mock_response(prompt)
    
    def _get_mock_response(self, prompt: str) -> str:
        """Generate a mock response for testing when LLM is not available."""
        if "rationale" in prompt.lower():
            return "This HS code was selected based on the product description matching the relevant heading criteria in the Harmonized System nomenclature."
        elif "clarify" in prompt.lower() or "question" in prompt.lower():
            return "Could you please provide more details about the material composition and intended use of this product?"
        elif "refine" in prompt.lower() or "enhance" in prompt.lower():
            return "Enhanced description with additional required attributes for HS classification."
        return "Mock response for development purposes."
    
    def generate_rationale(
        self, 
        hscode: str, 
        description: str, 
        keywords: List[str],
        confidence: float,
        chapter_notes: str = ""
    ) -> str:
        """
        Generate a plain-language rationale for an HS code prediction.
        
        Args:
            hscode: The predicted HS code
            description: Original product description
            keywords: Key terms extracted from description
            confidence: Confidence score
            chapter_notes: Relevant HS chapter notes
            
        Returns:
            Plain-language rationale explaining the prediction
        """
        cache_key = self._get_cache_key(
            f"rationale_{hscode}_{description}",
            {"keywords": keywords, "confidence": confidence}
        )
        
        if config.ENABLE_CACHING and cache_key in self.cache:
            return self.cache[cache_key]
        
        system_prompt = """You are an expert in HS (Harmonized System) code classification. 
        Your task is to explain why a specific HS code was selected for a product description 
        in plain, understandable language. Reference specific keywords and HS chapter criteria."""
        
        prompt = f"""Generate a clear, concise rationale explaining why HS code {hscode} was 
        selected for the product description: "{description}"

        Key information:
        - Relevant keywords: {', '.join(keywords[:10])}
        - Confidence score: {confidence:.2%}
        - HS Chapter notes: {chapter_notes[:500] if chapter_notes else 'Not available'}

        Format your response as a plain-language explanation that:
        1. References the relevant HS Heading (e.g., "Heading 8471")
        2. Explains the specific criteria match
        3. Maps keywords from the description to HS criteria
        4. Explains the confidence level

        Keep the response under 200 words."""
        
        start_time = time.time()
        rationale = self._call_llm(prompt, system_prompt, max_tokens=300)
        elapsed = time.time() - start_time
        
        if elapsed > config.MAX_RATIONALE_TIME:
            print(f"Warning: Rationale generation took {elapsed:.2f}s (exceeds {config.MAX_RATIONALE_TIME}s)")
        
        if config.ENABLE_CACHING:
            self.cache[cache_key] = rationale
        
        return rationale
    
    def detect_ambiguity(self, description: str) -> Tuple[bool, List[str]]:
        """
        Detect if a description is vague or ambiguous and generate clarifying questions.
        
        Args:
            description: Product description to analyze
            
        Returns:
            Tuple of (needs_clarification: bool, questions: List[str])
        """
        cache_key = self._get_cache_key(f"ambiguity_{description}")
        
        if config.ENABLE_CACHING and cache_key in self.cache:
            return self.cache[cache_key]
        
        system_prompt = """You are an expert in HS code classification. Your task is to identify 
        when a product description is too vague for accurate classification and generate the most 
        critical clarifying questions needed according to HS nomenclature."""
        
        prompt = f"""Analyze this product description for ambiguity: "{description}"

        Determine if this description is too vague for accurate HS code classification. 
        If it is vague, generate 2-4 specific, actionable questions that would help classify 
        the product according to HS nomenclature requirements.

        Focus on the most critical differentiating factors such as:
        - Material composition
        - Physical properties (size, weight, flexibility, etc.)
        - Intended use or function
        - Technical specifications

        Respond in JSON format:
        {{
            "needs_clarification": true/false,
            "questions": ["question1", "question2", ...]
        }}"""
        
        start_time = time.time()
        response = self._call_llm(prompt, system_prompt, max_tokens=200)
        elapsed = time.time() - start_time
        
        if elapsed > config.MAX_CLARIFICATION_TIME:
            print(f"Warning: Clarification detection took {elapsed:.2f}s")
        
        # Parse JSON response
        try:
            # Extract JSON from response
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                needs_clarification = result.get("needs_clarification", False)
                questions = result.get("questions", [])
            else:
                # Fallback parsing
                needs_clarification = "true" in response.lower() or "yes" in response.lower()
                questions = [q.strip() for q in response.split("\n") if "?" in q][:4]
        except:
            # Fallback: simple heuristic
            vague_indicators = ["item", "product", "thing", "stuff", "material"]
            needs_clarification = any(indicator in description.lower() for indicator in vague_indicators)
            questions = [
                "What is the primary material composition?",
                "What is the intended use or function?",
                "What are the key physical properties (size, weight, etc.)?"
            ] if needs_clarification else []
        
        result = (needs_clarification, questions)
        
        if config.ENABLE_CACHING:
            self.cache[cache_key] = result
        
        return result
    
    def refine_description(
        self, 
        description: str, 
        target_language: str = "en"
    ) -> Dict[str, any]:
        """
        Refine and enhance a product description to meet HS classification requirements.
        
        Args:
            description: Original product description
            target_language: Target language code
            
        Returns:
            Dictionary with original, refined description, and suggestions
        """
        cache_key = self._get_cache_key(f"refine_{description}_{target_language}")
        
        if config.ENABLE_CACHING and cache_key in self.cache:
            return self.cache[cache_key]
        
        system_prompt = """You are an expert in HS code classification. Your task is to enhance 
        product descriptions by adding missing mandatory information required for accurate HS 
        classification according to official nomenclature standards."""
        
        prompt = f"""Analyze this product description and enhance it for HS code classification: "{description}"

        Identify missing mandatory information required for HS classification and suggest a 
        refined description that includes:
        - Material composition (if applicable)
        - Physical properties (size, weight, dimensions, etc.)
        - Intended use or function
        - Technical specifications
        - Gender/type specifications (for apparel)
        - Construction details (for textiles)

        Respond in JSON format:
        {{
            "refined": "enhanced description with all required attributes",
            "suggestions": [
                {{"field": "material", "reason": "Required for Chapter 62 classification"}},
                ...
            ],
            "missing_fields": ["field1", "field2"]
        }}"""
        
        start_time = time.time()
        response = self._call_llm(prompt, system_prompt, max_tokens=300)
        elapsed = time.time() - start_time
        
        if elapsed > config.MAX_REFINEMENT_TIME:
            print(f"Warning: Description refinement took {elapsed:.2f}s")
        
        # Parse response
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                refined = result.get("refined", description)
                suggestions = result.get("suggestions", [])
                missing_fields = result.get("missing_fields", [])
            else:
                refined = description
                suggestions = []
                missing_fields = []
        except:
            refined = description
            suggestions = []
            missing_fields = []
        
        result = {
            "original": description,
            "refined": refined,
            "suggestions": suggestions,
            "missing_fields": missing_fields
        }
        
        if config.ENABLE_CACHING:
            self.cache[cache_key] = result
        
        return result
    
    def translate_text(self, text: str, source_lang: str, target_lang: str) -> str:
        """
        Translate text between languages while preserving technical terms.
        
        Args:
            text: Text to translate
            source_lang: Source language code
            target_lang: Target language code
            
        Returns:
            Translated text
        """
        if source_lang == target_lang:
            return text
        
        cache_key = self._get_cache_key(f"translate_{text}_{source_lang}_{target_lang}")
        
        if config.ENABLE_CACHING and cache_key in self.cache:
            return self.cache[cache_key]
        
        system_prompt = """You are a professional translator specializing in international trade 
        and customs documentation. Translate text while preserving technical terms, HS code 
        terminology, and trade-specific language."""
        
        prompt = f"""Translate the following text from {source_lang} to {target_lang}, 
        preserving all technical terms and HS code terminology:

        {text}

        Provide only the translation, no additional commentary."""
        
        translated = self._call_llm(prompt, system_prompt, max_tokens=500)
        
        if config.ENABLE_CACHING:
            self.cache[cache_key] = translated
        
        return translated
    
    def detect_language(self, text: str) -> str:
        """
        Detect the language of the input text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Language code (e.g., 'en', 'es', 'zh')
        """
        # Try to use langdetect library
        try:
            from langdetect import detect, LangDetectException
            try:
                detected = detect(text)
                # Map langdetect codes to our supported codes
                lang_map = {
                    "es": "es",
                    "zh-cn": "zh",
                    "zh-tw": "zh-TW",
                    "fr": "fr",
                    "de": "de",
                    "ja": "ja",
                    "pt": "pt",
                    "ar": "ar",
                    "en": "en"
                }
                return lang_map.get(detected, config.DEFAULT_LANGUAGE)
            except LangDetectException:
                return config.DEFAULT_LANGUAGE
        except ImportError:
            # Fallback: simple keyword-based detection
            text_lower = text.lower()
            if any(word in text_lower for word in ["el", "la", "de", "y", "en", "es", "un", "una"]):
                return "es"
            elif any(ord(char) > 127 for char in text):
                # Contains non-ASCII, likely Chinese/Japanese
                return "zh"
            return config.DEFAULT_LANGUAGE


# Global instance
genai_service = GenAIService()

