"""
Model Registry

Handles dynamic model registration, capability embedding generation,
and integration with the embedding store.
"""

from typing import Dict, List, Optional, Any
import numpy as np
import logging
from datetime import datetime

from embeddings.model_embeddings import get_embedding_store

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Central registry for dynamically registered models.
    
    Responsibilities:
    - Generate capability embeddings for new models
    - Update the embedding store with new models
    - Maintain model metadata consistency
    """
    
    def __init__(self):
        self.embedding_store = get_embedding_store()
    
    # NOTE: generate_capability_embedding is deprecated - no longer used
    # Models now use default balanced embeddings generated in model_service.py
    
    def register_model_in_embedding_store(
        self,
        model_id: str,
        embedding: np.ndarray,
        metadata: Dict[str, Any]
    ) -> bool:
        """
        Add a new model to the embedding store.
        
        Args:
            model_id: Unique identifier for the model
            embedding: 16-dimensional capability embedding
            metadata: Additional model metadata
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Add to embeddings dictionary
            self.embedding_store.embeddings[model_id] = embedding
            
            # Add to metadata dictionary
            from zoneinfo import ZoneInfo
            ist_time = datetime.now(ZoneInfo("Asia/Kolkata"))
            
            self.embedding_store.metadata[model_id] = {
                "model_name": metadata.get("model_name", ""),
                "model_endpoint": metadata.get("model_endpoint", ""),
                "rate_limit": metadata.get("rate_limit_info", {}),
                "is_active": metadata.get("is_active", True),
                "registered_at": ist_time.strftime("%Y-%m-%d %H:%M:%S IST")
            }
            
            # Save to disk immediately
            logger.info(f"[MODEL REGISTRY] Saving embedding store to disk...")
            try:
                self.embedding_store.save_embeddings()
                logger.info(f"[MODEL REGISTRY] Embedding store saved successfully")
            except Exception as save_error:
                logger.error(f"[MODEL REGISTRY] Failed to save embedding store: {str(save_error)}")
                raise  # Re-raise to trigger the outer except block
            
            logger.info(f"[MODEL REGISTRY] Successfully registered {model_id} in embedding store")
            logger.info(f"  Total models in store: {len(self.embedding_store.embeddings)}")
            
            return True
        except Exception as e:
            logger.error(f"[MODEL REGISTRY] Failed to register {model_id}: {str(e)}")
            import traceback
            logger.error(f"[MODEL REGISTRY] Traceback: {traceback.format_exc()}")
            return False
    
    def unregister_model(self, model_id: str) -> bool:
        """
        Remove a model from the embedding store.
        
        Args:
            model_id: Model to remove
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if model_id in self.embedding_store.embeddings:
                del self.embedding_store.embeddings[model_id]
            
            if model_id in self.embedding_store.metadata:
                del self.embedding_store.metadata[model_id]
            
            # Save changes
            self.embedding_store.save_embeddings()
            
            logger.info(f"[MODEL REGISTRY] Unregistered {model_id}")
            return True
        except Exception as e:
            logger.error(f"[MODEL REGISTRY] Failed to unregister {model_id}: {str(e)}")
            return False
    
    def get_registered_models(self) -> List[str]:
        """Get list of all registered model IDs."""
        return list(self.embedding_store.embeddings.keys())
    
    def get_model_metadata(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific model."""
        return self.embedding_store.metadata.get(model_id)
    
    def is_model_registered(self, model_id: str) -> bool:
        """Check if a model is already registered."""
        return model_id in self.embedding_store.embeddings


# Global registry instance
_model_registry = None


def get_model_registry() -> ModelRegistry:
    """Get the global model registry instance."""
    global _model_registry
    if _model_registry is None:
        _model_registry = ModelRegistry()
    return _model_registry
