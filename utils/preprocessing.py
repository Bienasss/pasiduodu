"""
Text Preprocessing Module

Cleans and prepares text data for NLP processing.
Handles normalization, encoding, and basic text cleaning.
"""

import re
from typing import List


def clean_text(text: str) -> str:
    """
    Clean and normalize text for processing.
    
    Args:
        text: Raw text input
        
    Returns:
        Cleaned text
    """
    text = re.sub(r'\s+', ' ', text)
    
    text = re.sub(r'[^\w\s€.,%()\-ĄČĘĖĮŠŲŪŽąčęėįšųūž]', ' ', text)
    
    text = ' '.join(text.split())
    
    return text.strip()


def split_into_sections(text: str, max_length: int = 500) -> List[str]:
    """
    Split text into smaller sections for embedding.
    
    Args:
        text: Input text
        max_length: Maximum characters per section
        
    Returns:
        List of text sections
    """
    sentences = re.split(r'[.!?]\s+', text)
    
    sections = []
    current_section = ""
    
    for sentence in sentences:
        if len(current_section) + len(sentence) < max_length:
            current_section += sentence + ". "
        else:
            if current_section:
                sections.append(current_section.strip())
            current_section = sentence + ". "
    
    if current_section:
        sections.append(current_section.strip())
    
    return sections if sections else [text]


def extract_key_info(text: str) -> dict:
    """
    Extract key information from bill text using simple patterns.
    
    Args:
        text: Bill text
        
    Returns:
        Dictionary with extracted information
    """
    info = {}
    
    date_pattern = r'(\d{4}-\d{2}-\d{2})'
    dates = re.findall(date_pattern, text)
    if dates:
        info['dates'] = dates
    
    amount_pattern = r'([\d,\.]+)\s*€'
    amounts = re.findall(amount_pattern, text)
    if amounts:
        info['amounts'] = [float(a.replace(',', '.')) for a in amounts]
    
    kwh_pattern = r'([\d,\.]+)\s*kWh'
    kwh_values = re.findall(kwh_pattern, text, re.IGNORECASE)
    if kwh_values:
        info['kwh'] = [float(k.replace(',', '.')) for k in kwh_values]
    
    return info


