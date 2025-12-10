"""NLP modules for electricity bill processing."""

try:
    from .embeddings import EmbeddingGenerator
    from .ner_extractor import BillNERExtractor
    from .chatbot import BillChatbot
    __all__ = ['EmbeddingGenerator', 'BillNERExtractor', 'BillChatbot']
except ImportError:
    # Graceful fallback if dependencies not installed yet
    __all__ = []

