"""
Embeddings Module

Handles model capability embeddings and similarity-based candidate selection.
"""

from .model_embeddings import ModelEmbeddingStore, get_embedding_store
from .similarity_search import SimilaritySearch, get_similarity_search

__all__ = [
    "ModelEmbeddingStore", 
    "get_embedding_store",
    "SimilaritySearch", 
    "get_similarity_search"
]
