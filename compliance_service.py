"""
Compliance service for generating regulatory summaries using RAG.
"""
import os
import json
import time
from typing import Dict, List, Optional
from datetime import datetime
import config
from genai_service import genai_service


class ComplianceService:
    """Service for generating compliance summaries using RAG."""
    
    def __init__(self):
        """Initialize the compliance service."""
        self.compliance_data = {}
        self.vector_db = None
        self._load_compliance_data()
    
    def _load_compliance_data(self):
        """Load compliance data from files or initialize with sample data."""
        compliance_path = config.COMPLIANCE_DATA_PATH
        
        if not os.path.exists(compliance_path):
            os.makedirs(compliance_path, exist_ok=True)
            # Initialize with sample data
            self._initialize_sample_data()
        else:
            # Load existing data
            for country in ["US", "EU", "CN", "JP"]:
                country_file = os.path.join(compliance_path, f"{country}_compliance.json")
                if os.path.exists(country_file):
                    with open(country_file, 'r') as f:
                        self.compliance_data[country] = json.load(f)
    
    def _initialize_sample_data(self):
        """Initialize sample compliance data for demonstration."""
        sample_data = {
            "US": {
                "3004.90.90": {
                    "duties": {"rate": 6.5, "currency": "USD"},
                    "permits": ["FDA import permit required (Chapter 30 - Pharmaceutical products)"],
                    "risk_flags": ["HIGH RISK: Subject to increased customs scrutiny"],
                    "documentation": [
                        "Commercial invoice",
                        "Packing list",
                        "Certificate of Analysis (for pharmaceutical products)",
                        "FDA Form 2877"
                    ],
                    "sources": [
                        "FDA Import Regulations (21 CFR Part 1)",
                        "HTSUS Chapter 30 Notes"
                    ],
                    "last_updated": "2024-01-15"
                },
                "8471.30.00": {
                    "duties": {"rate": 0.0, "currency": "USD"},
                    "permits": [],
                    "risk_flags": [],
                    "documentation": ["Commercial invoice", "Packing list"],
                    "sources": ["HTSUS Chapter 84 Notes"],
                    "last_updated": "2024-01-10"
                }
            }
        }
        
        for country, data in sample_data.items():
            country_file = os.path.join(config.COMPLIANCE_DATA_PATH, f"{country}_compliance.json")
            with open(country_file, 'w') as f:
                json.dump(data, f, indent=2)
            self.compliance_data[country] = data
    
    def get_compliance_summary(
        self, 
        hscode: str, 
        destination_country: str = "US",
        origin_country: Optional[str] = None
    ) -> Dict:
        """
        Generate a compliance summary for an HS code.
        
        Args:
            hscode: HS code to get compliance information for
            destination_country: Destination country code
            origin_country: Origin country code (optional)
            
        Returns:
            Dictionary with compliance information
        """
        start_time = time.time()
        
        # Get base compliance data
        base_data = self._get_base_compliance_data(hscode, destination_country)
        
        # Use RAG to enhance with LLM-generated summary
        summary_text = self._generate_summary_with_rag(hscode, base_data, destination_country, origin_country)
        
        # Structure the response
        result = {
            "hscode": hscode,
            "destination_country": destination_country,
            "duties": base_data.get("duties", {"rate": 0.0, "currency": "USD"}),
            "permits": base_data.get("permits", []),
            "risk_flags": base_data.get("risk_flags", []),
            "documentation": base_data.get("documentation", []),
            "sources": base_data.get("sources", []),
            "summary": summary_text,
            "last_updated": base_data.get("last_updated", datetime.now().isoformat())
        }
        
        elapsed = time.time() - start_time
        if elapsed > config.MAX_COMPLIANCE_TIME:
            print(f"Warning: Compliance summary generation took {elapsed:.2f}s")
        
        return result
    
    def _get_base_compliance_data(self, hscode: str, country: str) -> Dict:
        """Get base compliance data from stored files."""
        # Extract chapter from HS code (first 2 digits)
        chapter = hscode[:2] if len(hscode) >= 2 else ""
        
        # Check if we have specific data for this HS code
        if country in self.compliance_data:
            country_data = self.compliance_data[country]
            if hscode in country_data:
                return country_data[hscode]
            
            # Try to find chapter-level data
            for code, data in country_data.items():
                if code.startswith(chapter):
                    return data
        
        # Return default/empty structure
        return {
            "duties": {"rate": 0.0, "currency": "USD"},
            "permits": [],
            "risk_flags": [],
            "documentation": ["Commercial invoice", "Packing list"],
            "sources": [],
            "last_updated": datetime.now().isoformat()
        }
    
    def _generate_summary_with_rag(
        self, 
        hscode: str, 
        base_data: Dict, 
        destination: str,
        origin: Optional[str]
    ) -> str:
        """Generate a compliance summary using RAG."""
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
        
        summary = genai_service._call_llm(prompt, system_prompt, max_tokens=200)
        return summary
    
    def update_compliance_data(self, country: str, hscode: str, data: Dict):
        """Update compliance data for a specific country and HS code."""
        if country not in self.compliance_data:
            self.compliance_data[country] = {}
        
        self.compliance_data[country][hscode] = {
            **data,
            "last_updated": datetime.now().isoformat()
        }
        
        # Persist to file
        country_file = os.path.join(config.COMPLIANCE_DATA_PATH, f"{country}_compliance.json")
        with open(country_file, 'w') as f:
            json.dump(self.compliance_data[country], f, indent=2)


# Global instance
compliance_service = ComplianceService()

