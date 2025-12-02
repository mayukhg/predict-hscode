"""
AI Engine Plugins - Individual AI capability implementations.
"""
import json
import re
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


class BasePlugin(ABC):
    """Base class for AI capability plugins."""
    
    def __init__(self, provider, config: Dict[str, Any]):
        """Initialize the plugin."""
        self.provider = provider
        self.config = config
        self.name = self.__class__.__name__
        self.cache = {}  # Simple in-memory cache
    
    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the plugin capability."""
        pass
    
    def _call_llm(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        """Call the LLM provider."""
        try:
            return self.provider.generate(prompt, system_prompt, **kwargs)
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise


class RationalePlugin(BasePlugin):
    """Plugin for generating prediction rationales."""
    
    def execute(self, hscode: str, description: str, keywords: List[str], 
                confidence: float, chapter_notes: str = "", **kwargs) -> Dict[str, Any]:
        """Generate rationale for HS code prediction."""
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
        
        rationale = self._call_llm(prompt, system_prompt, max_tokens=300)
        
        return {
            "rationale": rationale,
            "hscode": hscode,
            "confidence": confidence
        }


class ClarificationPlugin(BasePlugin):
    """Plugin for detecting ambiguity and generating clarifying questions."""
    
    def execute(self, description: str, **kwargs) -> Dict[str, Any]:
        """Detect ambiguity and generate clarifying questions."""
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
        
        response = self._call_llm(prompt, system_prompt, max_tokens=200)
        
        # Parse JSON response
        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                needs_clarification = result.get("needs_clarification", False)
                questions = result.get("questions", [])
            else:
                needs_clarification = "true" in response.lower()
                questions = [q.strip() for q in response.split("\n") if "?" in q][:4]
        except:
            vague_indicators = ["item", "product", "thing", "stuff", "material"]
            needs_clarification = any(indicator in description.lower() for indicator in vague_indicators)
            questions = [
                "What is the primary material composition?",
                "What is the intended use or function?",
                "What are the key physical properties (size, weight, etc.)?"
            ] if needs_clarification else []
        
        return {
            "needs_clarification": needs_clarification,
            "questions": questions
        }


class RefinementPlugin(BasePlugin):
    """Plugin for refining and enhancing product descriptions."""
    
    def execute(self, description: str, target_language: str = "en", **kwargs) -> Dict[str, Any]:
        """Refine and enhance a product description."""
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
        
        response = self._call_llm(prompt, system_prompt, max_tokens=300)
        
        # Parse response
        try:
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
        
        return {
            "original": description,
            "refined": refined,
            "suggestions": suggestions,
            "missing_fields": missing_fields
        }


class TranslationPlugin(BasePlugin):
    """Plugin for multilingual translation."""
    
    def execute(self, text: str, source_lang: str, target_lang: str, **kwargs) -> Dict[str, Any]:
        """Translate text between languages."""
        if source_lang == target_lang:
            return {"translated": text, "source_lang": source_lang, "target_lang": target_lang}
        
        system_prompt = """You are a professional translator specializing in international trade 
        and customs documentation. Translate text while preserving technical terms, HS code 
        terminology, and trade-specific language."""
        
        prompt = f"""Translate the following text from {source_lang} to {target_lang}, 
        preserving all technical terms and HS code terminology:

        {text}

        Provide only the translation, no additional commentary."""
        
        translated = self._call_llm(prompt, system_prompt, max_tokens=500)
        
        return {
            "translated": translated,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "original": text
        }
    
    def detect_language(self, text: str) -> str:
        """Detect the language of input text."""
        try:
            from langdetect import detect, LangDetectException
            try:
                detected = detect(text)
                lang_map = {
                    "es": "es", "zh-cn": "zh", "zh-tw": "zh-TW",
                    "fr": "fr", "de": "de", "ja": "ja", "pt": "pt", "ar": "ar", "en": "en"
                }
                return lang_map.get(detected, "en")
            except LangDetectException:
                return "en"
        except ImportError:
            # Fallback heuristic
            text_lower = text.lower()
            if any(word in text_lower for word in ["el", "la", "de", "y", "en", "es", "un", "una"]):
                return "es"
            elif any(ord(char) > 127 for char in text):
                return "zh"
            return "en"


class CompliancePlugin(BasePlugin):
    """Plugin for generating compliance summaries."""
    
    def __init__(self, provider, config: Dict[str, Any]):
        """Initialize compliance plugin with compliance service."""
        super().__init__(provider, config)
        # Import here to avoid circular dependency
        try:
            from compliance_service import compliance_service
            self.compliance_service = compliance_service
        except ImportError:
            self.compliance_service = None
    
    def execute(self, hscode: str, destination: str, 
                origin: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Generate compliance summary using RAG."""
        # Get base compliance data
        if self.compliance_service:
            base_data = self.compliance_service._get_base_compliance_data(hscode, destination)
        else:
            base_data = {
                "duties": {"rate": 0.0, "currency": "USD"},
                "permits": [],
                "risk_flags": [],
                "documentation": []
            }
        
        system_prompt = """You are an expert in international trade compliance and customs regulations. 
        Your task is to generate clear, actionable compliance summaries for HS codes."""
        
        prompt = f"""Generate a concise compliance summary for HS code {hscode} being imported to {destination} 
        {f'from {origin}' if origin else ''}.

        Base information:
        - Duties: {base_data.get('duties', {})}
        - Required permits: {', '.join(base_data.get('permits', []))}
        - Risk flags: {', '.join(base_data.get('risk_flags', []))}
        - Required documentation: {', '.join(base_data.get('documentation', []))}

        Provide a clear, actionable summary (2-3 sentences) that highlights:
        1. Key compliance requirements
        2. Important restrictions or considerations
        3. Required documentation

        Keep it concise and actionable."""
        
        summary = self._call_llm(prompt, system_prompt, max_tokens=200)
        
        return {
            "summary": summary,
            "hscode": hscode,
            "destination": destination,
            "base_data": base_data
        }

