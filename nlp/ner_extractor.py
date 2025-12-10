"""
Named Entity Recognition (NER) Module for Electricity Bill Components

This module extracts key information from electricity bills using rule-based NER.
It identifies bill components such as energy costs, distribution fees, etc.

Academic approach:
- Rule-based NER is suitable for structured documents like bills
- Pattern matching works well for Lithuanian financial terms
- Could be extended with transformer-based NER (e.g., spaCy) for production
"""

import re
from typing import Dict, List, Optional


class BillNERExtractor:
    """Extracts bill components using rule-based NER patterns."""
    
    def __init__(self):
        """Initialize NER patterns for Lithuanian electricity bill terms."""
        self.patterns = {
            "energijos_kaina": [
                r"elektros\s+kaina\s*\([^\)]*\)\s*:\s*([\d,\.]+)\s*€",
                r"elektros\s+kaina\s*:\s*([\d,\.]+)\s*€",
                r"energijos\s+kaina\s*:\s*([\d,\.]+)\s*€",
                r"energijos\s+tarifas\s*:\s*([\d,\.]+)\s*€",
            ],
            "skirstymas": [
                r"skirstymo\s+paslauga[:\s]+([\d,\.]+\s*€)",
                r"skirstymas[:\s]+([\d,\.]+\s*€)",
            ],
            "perdavimo_paslaugos": [
                r"perdavimo\s+paslauga[:\s]+([\d,\.]+\s*€)",
                r"perdavimas[:\s]+([\d,\.]+\s*€)",
            ],
            "pvm": [
                r"PVM\s+\(21%\)[:\s]+([\d,\.]+\s*€)",
                r"priedo\s+vertės\s+mokestis[:\s]+([\d,\.]+\s*€)",
                r"PVM[:\s]+([\d,\.]+\s*€)",
            ],
            "viso": [
                r"viso\s+mokėti[:\s]+([\d,\.]+\s*€)",
                r"bendra\s+suma[:\s]+([\d,\.]+\s*€)",
                r"iš viso[:\s]+([\d,\.]+\s*€)",
            ],
            "suvartojimas": [
                r"suvartota\s+energija[:\s]+([\d,\.]+)\s*kwh",
                r"suvartota\s+energija[:\s]+([\d,\.]+)\s*(?=kwh|$)",
                r"suvartota[:\s]+([\d,\.]+)\s*kwh",
                r"suvartojimas[:\s]+([\d,\.]+)\s*kwh",
                r"energijos\s+kiekis[:\s]+([\d,\.]+)\s*kwh",
            ],
            "tarifas": [
                r"tarifas[:\s]+([\d,\.]+)\s*€/kWh",
                r"kaina[:\s]+([\d,\.]+)\s*€/kWh",
            ],
        }
    
    def extract(self, text: str) -> Dict[str, Optional[str]]:
        """
        Extract bill components from text.
        
        Args:
            text: Bill text to extract information from
            
        Returns:
            Dictionary with extracted components and their values
        """
        text_original = text
        text_lower = text.lower()
        extracted = {}
        
        for component, patterns in self.patterns.items():
            value = None
            for pattern in patterns:
                match = re.search(pattern, text_lower, re.IGNORECASE)
                if match:
                    value = match.group(1).strip()
                    break
            extracted[component] = value
        
        return extracted
    
    def extract_structured_data(self, text: str) -> Dict[str, float]:
        """
        Extract numeric values from bill text.
        
        Args:
            text: Bill text
            
        Returns:
            Dictionary with component names and numeric values
        """
        extracted_text = self.extract(text)
        structured = {}
        
        for key, value in extracted_text.items():
            if value:
                number_match = re.search(r"([\d,\.]+)", value.replace(",", "."))
                if number_match:
                    try:
                        structured[key] = float(number_match.group(1))
                    except ValueError:
                        pass
        
        return structured
    
    def extract_all_entities(self, text: str) -> List[Dict[str, str]]:
        """
        Extract all found entities with their positions.
        
        Args:
            text: Bill text
            
        Returns:
            List of entities with their labels and values
        """
        extracted = self.extract(text)
        entities = []
        
        for label, value in extracted.items():
            if value:
                entities.append({
                    "label": label,
                    "value": value,
                    "type": "BILL_COMPONENT"
                })
        
        return entities


