"""
Model Embedding Store

Stores and manages model capability embeddings locally.
Loads from and saves to JSON file for persistence.
Can be extended to use a vector database in the future.
"""

import numpy as np
import json
import os
from typing import Dict, List
from pathlib import Path


class ModelEmbeddingStore:
    """
    Local storage for model capability embeddings.
    Loads from and saves to JSON file for persistence.
    
    Each model has a capability vector that encodes:
    - Task types (coding, reasoning, math, chat, etc.)
    - Performance characteristics (speed, quality, etc.)
    - Specializations
    """
    
    def __init__(self, embeddings_file: str = None):
        """
        Initialize the embedding store.
        
        Args:
            embeddings_file: Path to JSON file with embeddings. 
                           If None, uses default location.
        """
        if embeddings_file is None:
            # Use default location in embeddings folder
            current_dir = Path(__file__).parent
            embeddings_file = current_dir / "model_embeddings.json"
        
        self.embeddings_file = Path(embeddings_file)
        self.embeddings: Dict[str, np.ndarray] = {}
        self.metadata: Dict[str, Dict] = {}
        self.dimension_names: List[str] = []
        
        # Load embeddings from JSON file
        self._load_from_file()
    
    def _load_from_file(self):
        """Load embeddings from JSON file."""
        if not self.embeddings_file.exists():
            print(f"⚠️  Embeddings file not found: {self.embeddings_file}")
            print("   Creating default embeddings...")
            self._create_default_embeddings()
            self._save_to_file()
            return
        
        try:
            with open(self.embeddings_file, 'r') as f:
                data = json.load(f)
            
            # Load dimension names
            self.dimension_names = data.get("dimension_names", [])
            
            # Load embeddings and metadata
            embeddings_data = data.get("embeddings", {})
            for model_id, model_data in embeddings_data.items():
                # Convert list to numpy array and normalize
                embedding = np.array(model_data["embedding"])
                self.embeddings[model_id] = self._normalize(embedding)
                self.metadata[model_id] = model_data.get("metadata", {})
            
            print(f"✅ Loaded {len(self.embeddings)} model embeddings")
            
        except Exception as e:
            print(f"❌ Error loading embeddings: {e}")
            print("   Creating default embeddings...")
            self._create_default_embeddings()
    
    def _create_default_embeddings(self):
        """Create default embeddings if file doesn't exist."""
        # Dimension names
        self.dimension_names = [
            "coding", "reasoning", "math", "chat", "creative", "multilingual",
            "speed", "quality", "context_size", "reliability", "cost_efficiency",
            "general_purpose", "technical_writing", "summarization", "qa",
            "instruction_following"
        ]
        
        # Default embeddings (16 dimensions)
        default_data = {
            "llama-3.3-70b-versatile": {
                "embedding": [0.95, 0.90, 0.85, 0.70, 0.75, 0.80, 0.60, 0.95, 
                            0.85, 0.90, 0.70, 0.85, 0.90, 0.85, 0.90, 0.95],
                "metadata": {
                    "name": "Llama 3.3 70B Versatile",
                    "provider": "Groq",
                    "context_window": 131072,
                    "cost_category": 3
                }
            },
            "llama-3.1-70b-versatile": {
                "embedding": [0.90, 0.85, 0.80, 0.75, 0.70, 0.75, 0.65, 0.90,
                            0.80, 0.85, 0.75, 0.80, 0.85, 0.80, 0.85, 0.90],
                "metadata": {
                    "name": "Llama 3.1 70B Versatile",
                    "provider": "Groq",
                    "context_window": 131072,
                    "cost_category": 3
                }
            },
            "llama-3.1-8b-instant": {
                "embedding": [0.70, 0.65, 0.60, 0.80, 0.65, 0.60, 0.95, 0.70,
                            0.70, 0.75, 0.90, 0.85, 0.70, 0.75, 0.85, 0.80],
                "metadata": {
                    "name": "Llama 3.1 8B Instant",
                    "provider": "Groq",
                    "context_window": 131072,
                    "cost_category": 1
                }
            },
            "mixtral-8x7b-32768": {
                "embedding": [0.80, 0.75, 0.70, 0.70, 0.80, 0.95, 0.70, 0.80,
                            0.75, 0.80, 0.75, 0.75, 0.75, 0.80, 0.80, 0.85],
                "metadata": {
                    "name": "Mixtral 8x7B",
                    "provider": "Groq",
                    "context_window": 32768,
                    "cost_category": 2
                }
            },
            "gemma2-9b-it": {
                "embedding": [0.75, 0.70, 0.65, 0.75, 0.70, 0.65, 0.80, 0.75,
                            0.60, 0.70, 0.85, 0.80, 0.70, 0.75, 0.80, 0.85],
                "metadata": {
                    "name": "Gemma 2 9B IT",
                    "provider": "Groq",
                    "context_window": 8192,
                    "cost_category": 1
                }
            }
        }
        
        for model_id, model_data in default_data.items():
            embedding = np.array(model_data["embedding"])
            self.embeddings[model_id] = self._normalize(embedding)
            self.metadata[model_id] = model_data["metadata"]
    
    def _save_to_file(self):
        """Save current embeddings to JSON file."""
        try:
            # Prepare data structure
            embeddings_data = {}
            for model_id, embedding in self.embeddings.items():
                embeddings_data[model_id] = {
                    "embedding": embedding.tolist(),
                    "metadata": self.metadata.get(model_id, {})
                }
            
            data = {
                "embeddings": embeddings_data,
                "dimension_names": self.dimension_names,
                "version": "1.0",
                "last_updated": "2025-12-26"
            }
            
            # Create directory if needed
            self.embeddings_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Write to file
            with open(self.embeddings_file, 'w') as f:
                json.dump(data, f, indent=2)
            
            print(f"✅ Saved {len(self.embeddings)} model embeddings to {self.embeddings_file.name}")
            
        except Exception as e:
            print(f"❌ Error saving embeddings: {e}")
    
    def save_embeddings(self):
        """Public method to save embeddings (alias for _save_to_file)."""
        self._save_to_file()
    
    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        """Normalize a vector to unit length."""
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm
    
    def get_embedding(self, model_id: str) -> np.ndarray:
        """Get the capability embedding for a specific model."""
        return self.embeddings.get(model_id, np.zeros(16))
    
    def get_all_models(self) -> List[str]:
        """Get list of all models with embeddings."""
        return list(self.embeddings.keys())
    
    def add_model_embedding(self, model_id: str, embedding: np.ndarray, metadata: Dict = None):
        """
        Add or update a model's capability embedding.
        
        Args:
            model_id: Model identifier
            embedding: 16-dimensional capability vector
            metadata: Optional metadata (name, provider, context_window, etc.)
        """
        if len(embedding) != 16:
            raise ValueError(f"Embedding must be 16-dimensional, got {len(embedding)}")
        
        self.embeddings[model_id] = self._normalize(embedding)
        if metadata:
            self.metadata[model_id] = metadata
        
        # Save to file after adding new embedding
        self._save_to_file()
        print(f"✅ Added/updated embedding for {model_id}")
    
    def update_embedding(self, model_id: str, embedding: List[float]):
        """
        Update an existing model's embedding (for adaptive learning).
        
        Args:
            model_id: Model identifier
            embedding: New 16-dimensional capability vector (as list)
        """
        if len(embedding) != 16:
            raise ValueError(f"Embedding must be 16-dimensional, got {len(embedding)}")
        
        embedding_array = np.array(embedding)
        self.embeddings[model_id] = self._normalize(embedding_array)
        self._save_to_file()
    
    def get_model_metadata(self, model_id: str) -> Dict:
        """
        Get human-readable metadata for a model based on its embedding.
        
        Returns:
            Dictionary with model capabilities and characteristics
        """
        embedding = self.get_embedding(model_id)
        if np.all(embedding == 0):
            return {"error": "Model not found"}
        
        # Use stored dimension names or fallback
        dimension_names = self.dimension_names if self.dimension_names else [
            "coding", "reasoning", "math", "chat", "creative", "multilingual",
            "speed", "quality", "context_size", "reliability", "cost_efficiency",
            "general_purpose", "technical_writing", "summarization", "qa",
            "instruction_following"
        ]
        
        # Get stored metadata or generate from embedding
        stored_metadata = self.metadata.get(model_id, {})
        
        return {
            "model_id": model_id,
            "name": stored_metadata.get("name", model_id),
            "provider": stored_metadata.get("provider", "Unknown"),
            "context_window": stored_metadata.get("context_window", "Unknown"),
            "cost_category": stored_metadata.get("cost_category", "Unknown"),
            "capabilities": {
                name: float(embedding[i])
                for i, name in enumerate(dimension_names)
            },
            "top_strengths": self._get_top_strengths(embedding, dimension_names, k=3)
        }
    
    def _get_top_strengths(self, embedding: np.ndarray, dimension_names: List[str], k: int = 3) -> List[str]:
        """Get the top K strengths of a model."""
        indices = np.argsort(embedding)[-k:][::-1]
        return [dimension_names[i] for i in indices]


# Global singleton instance
_embedding_store = None


def get_embedding_store() -> ModelEmbeddingStore:
    """Get the global embedding store instance."""
    global _embedding_store
    if _embedding_store is None:
        _embedding_store = ModelEmbeddingStore()
    return _embedding_store
