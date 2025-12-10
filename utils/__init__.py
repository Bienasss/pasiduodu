"""Utility modules for file processing and text preprocessing."""

try:
    from .pdf_reader import extract_text_from_pdf, read_text_file
    from .preprocessing import clean_text, split_into_sections, extract_key_info
    from .data_loader import ElectricityDataLoader
    from .bill_generator import generate_bill_from_consumption, generate_bill_from_fizasm_data, create_sample_bills_list
    __all__ = ['extract_text_from_pdf', 'read_text_file', 'clean_text', 'split_into_sections', 'extract_key_info', 'ElectricityDataLoader', 'generate_bill_from_consumption', 'generate_bill_from_fizasm_data', 'create_sample_bills_list']
except ImportError:
    # Graceful fallback if dependencies not installed yet
    __all__ = []

