"""
Text Vectorization Module using Sentence Transformers

This module implements document embedding and similarity search functionality.
It uses the all-MiniLM-L6-v2 model for generating semantic embeddings.

Academic justification:
- Sentence Transformers provide high-quality semantic embeddings
- Better than TF-IDF for understanding meaning (semantic similarity)
- More efficient than full BERT for Q&A tasks
- Cosine similarity enables semantic search over documents
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple


class EmbeddingGenerator:
    """Generates embeddings for text documents using Sentence Transformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the Sentence Transformer model to use
        """
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, documents: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of documents.
        
        Args:
            documents: List of text documents to embed
            
        Returns:
            numpy array of embeddings with shape (n_documents, embedding_dim)
        """
        embeddings = self.model.encode(documents, show_progress_bar=False)
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query.
        
        Args:
            query: Query text to embed
            
        Returns:
            numpy array with shape (embedding_dim,)
        """
        embedding = self.model.encode([query], show_progress_bar=False)
        return embedding[0]
    
    def retrieve_relevant_sections(
        self, 
        query: str, 
        documents: List[str], 
        embeddings: np.ndarray,
        top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Retrieve most relevant document sections for a query using cosine similarity.
        
        Args:
            query: User query text
            documents: List of document texts
            embeddings: Pre-computed document embeddings
            top_k: Number of top results to return
            
        Returns:
            List of tuples (document_text, similarity_score) sorted by relevance
        """
        query_embedding = self.embed_query(query)
        query_embedding = query_embedding.reshape(1, -1)
        
        similarities = cosine_similarity(query_embedding, embeddings)[0]
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = [
            (documents[idx], float(similarities[idx])) 
            for idx in top_indices 
            if similarities[idx] > 0.05
        ]
        
        if not results and len(documents) > 0:
            best_idx = top_indices[0]
            results = [(documents[best_idx], float(similarities[best_idx]))]
        
        return results


