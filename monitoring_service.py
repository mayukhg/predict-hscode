"""
Monitoring service for automated rule change detection.
"""
import os
import json
import time
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import config
from genai_service import genai_service


class MonitoringService:
    """Service for monitoring and detecting HS rule changes."""
    
    def __init__(self):
        """Initialize the monitoring service."""
        self.changes_db_path = "data/monitoring/changes.json"
        self.last_check = None
        self.detected_changes = []
        self._load_changes_db()
    
    def _load_changes_db(self):
        """Load previously detected changes."""
        if os.path.exists(self.changes_db_path):
            with open(self.changes_db_path, 'r') as f:
                data = json.load(f)
                self.detected_changes = data.get("changes", [])
                self.last_check = data.get("last_check")
        else:
            os.makedirs(os.path.dirname(self.changes_db_path), exist_ok=True)
            self.detected_changes = []
            self.last_check = None
    
    def _save_changes_db(self):
        """Save detected changes to database."""
        data = {
            "last_check": self.last_check,
            "changes": self.detected_changes
        }
        with open(self.changes_db_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def check_for_changes(self) -> List[Dict]:
        """
        Check for new rule changes from official sources.
        
        Returns:
            List of detected changes
        """
        if not config.MONITORING_ENABLED:
            return []
        
        # In a real implementation, this would:
        # 1. Fetch from WCO feeds
        # 2. Parse official documents
        # 3. Use LLM to extract changes
        # For now, we'll simulate with sample detection
        
        new_changes = self._simulate_change_detection()
        
        # Filter out already detected changes
        existing_ids = {c.get("id") for c in self.detected_changes}
        truly_new = [c for c in new_changes if c.get("id") not in existing_ids]
        
        if truly_new:
            self.detected_changes.extend(truly_new)
            self.last_check = datetime.now().isoformat()
            self._save_changes_db()
        
        return truly_new
    
    def _simulate_change_detection(self) -> List[Dict]:
        """Simulate change detection (replace with actual monitoring in production)."""
        # This is a placeholder - in production, this would:
        # 1. Fetch from WCO website/API
        # 2. Parse PDFs/documents
        # 3. Use LLM to extract structured changes
        
        sample_changes = [
            {
                "id": f"change-{int(time.time())}",
                "type": "Modified Criteria",
                "hscode": "8471.30",
                "description": "Weight limit changed from 10kg to 12kg for portable computers",
                "impact": "high",
                "date_detected": datetime.now().isoformat(),
                "source": "WCO Amendment Circular No. 15",
                "affected_predictions": 0  # Will be calculated
            }
        ]
        
        return sample_changes
    
    def analyze_change_impact(self, change: Dict) -> Dict:
        """
        Analyze the impact of a detected change.
        
        Args:
            change: Change dictionary
            
        Returns:
            Dictionary with impact analysis
        """
        system_prompt = """You are an expert in HS code classification. Analyze the impact 
        of rule changes on existing classifications."""
        
        prompt = f"""Analyze the impact of this HS rule change:

        Type: {change.get('type')}
        HS Code: {change.get('hscode')}
        Description: {change.get('description')}

        Determine:
        1. How many existing product descriptions might be affected
        2. What types of products need re-evaluation
        3. Priority level (high/medium/low)

        Respond in JSON format:
        {{
            "affected_count": estimated_number,
            "product_types": ["type1", "type2"],
            "priority": "high/medium/low",
            "recommendations": ["recommendation1", ...]
        }}"""
        
        response = genai_service._call_llm(prompt, system_prompt, max_tokens=300)
        
        # Parse response
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                impact = json.loads(json_match.group())
            else:
                impact = {
                    "affected_count": 0,
                    "product_types": [],
                    "priority": change.get("impact", "medium"),
                    "recommendations": []
                }
        except:
            impact = {
                "affected_count": 0,
                "product_types": [],
                "priority": change.get("impact", "medium"),
                "recommendations": []
            }
        
        return impact
    
    def generate_training_examples(self, change: Dict) -> List[Dict]:
        """
        Generate synthetic training examples based on a rule change.
        
        Args:
            change: Change dictionary
            
        Returns:
            List of training examples
        """
        system_prompt = """You are an expert in HS code classification. Generate realistic 
        training examples that reflect new or updated classification rules."""
        
        prompt = f"""Based on this HS rule change, generate 3-5 realistic product description 
        examples that would be classified under the new/updated rule:

        Change: {change.get('description')}
        HS Code: {change.get('hscode')}

        Generate examples in JSON format:
        {{
            "examples": [
                {{"item_description": "description1", "hscode": "code1"}},
                ...
            ]
        }}"""
        
        response = genai_service._call_llm(prompt, system_prompt, max_tokens=500)
        
        # Parse response
        try:
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                examples = result.get("examples", [])
            else:
                examples = []
        except:
            examples = []
        
        return examples
    
    def get_recent_changes(self, days: int = 30) -> List[Dict]:
        """
        Get changes detected in the last N days.
        
        Args:
            days: Number of days to look back
            
        Returns:
            List of recent changes
        """
        cutoff_date = datetime.now() - timedelta(days=days)
        
        recent = []
        for change in self.detected_changes:
            date_str = change.get("date_detected")
            if date_str:
                try:
                    change_date = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
                    if change_date >= cutoff_date:
                        recent.append(change)
                except:
                    continue
        
        return recent
    
    def get_changes_by_impact(self, impact_level: str = "high") -> List[Dict]:
        """
        Get changes filtered by impact level.
        
        Args:
            impact_level: Impact level (high/medium/low)
            
        Returns:
            List of changes with specified impact
        """
        return [c for c in self.detected_changes if c.get("impact") == impact_level]


# Global instance
monitoring_service = MonitoringService()

