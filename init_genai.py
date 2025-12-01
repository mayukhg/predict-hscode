"""
Initialization script for GenAI features.
This script sets up necessary data directories and sample data.
"""
import os
import json
from datetime import datetime

def init_compliance_data():
    """Initialize sample compliance data."""
    compliance_path = "data/compliance"
    os.makedirs(compliance_path, exist_ok=True)
    
    # Sample compliance data for common HS codes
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
                "last_updated": datetime.now().isoformat()
            },
            "8471.30.00": {
                "duties": {"rate": 0.0, "currency": "USD"},
                "permits": [],
                "risk_flags": [],
                "documentation": ["Commercial invoice", "Packing list"],
                "sources": ["HTSUS Chapter 84 Notes"],
                "last_updated": datetime.now().isoformat()
            },
            "8517.12.30": {
                "duties": {"rate": 0.0, "currency": "USD"},
                "permits": [],
                "risk_flags": [],
                "documentation": ["Commercial invoice", "Packing list"],
                "sources": ["HTSUS Chapter 85 Notes"],
                "last_updated": datetime.now().isoformat()
            }
        },
        "EU": {
            "8471.30.00": {
                "duties": {"rate": 0.0, "currency": "EUR"},
                "permits": [],
                "risk_flags": [],
                "documentation": ["Commercial invoice", "Packing list", "EUR.1 certificate"],
                "sources": ["EU Combined Nomenclature"],
                "last_updated": datetime.now().isoformat()
            }
        }
    }
    
    for country, data in sample_data.items():
        country_file = os.path.join(compliance_path, f"{country}_compliance.json")
        with open(country_file, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Created compliance data for {country}")

def init_monitoring_data():
    """Initialize monitoring data directory."""
    monitoring_path = "data/monitoring"
    os.makedirs(monitoring_path, exist_ok=True)
    
    # Initialize empty changes database
    changes_file = os.path.join(monitoring_path, "changes.json")
    if not os.path.exists(changes_file):
        initial_data = {
            "last_check": None,
            "changes": []
        }
        with open(changes_file, 'w') as f:
            json.dump(initial_data, f, indent=2)
        print("Initialized monitoring changes database")

def init_vector_db():
    """Initialize vector database directory."""
    vector_db_path = "data/vector_db"
    os.makedirs(vector_db_path, exist_ok=True)
    print("Initialized vector database directory")

def main():
    """Main initialization function."""
    print("Initializing GenAI features...")
    
    # Create all necessary directories
    os.makedirs("data/compliance", exist_ok=True)
    os.makedirs("data/monitoring", exist_ok=True)
    os.makedirs("data/vector_db", exist_ok=True)
    
    # Initialize data
    init_compliance_data()
    init_monitoring_data()
    init_vector_db()
    
    print("\nGenAI initialization complete!")
    print("\nNext steps:")
    print("1. Set your LLM API keys in environment variables or .env file")
    print("2. Run 'python train.py' to train the model (if not already done)")
    print("3. Run 'python main.py' to start the API server")

if __name__ == "__main__":
    main()

