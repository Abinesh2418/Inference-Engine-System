"""
Model Service

Business logic layer for model registration and management.
Coordinates between the database, embedding store, and usage tracker.
"""

from typing import Dict, List, Optional, Any
import logging
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from model_registration.model_schema import RegisteredModel
from model_registration.model_registry import get_model_registry
from core.tracking.usage_tracker import get_usage_tracker
from model_object_creation.database import SessionLocal

logger = logging.getLogger(__name__)


class ModelService:
    """
    Service layer for model registration operations.
    
    Handles:
    - Database persistence
    - Embedding generation and storage
    - Usage tracker initialization
    - Validation and error handling
    """
    
    @staticmethod
    def register_model(
        model_id: str,
        model_name: str,
        model_endpoint: str,
        rate_limit_info: Optional[Dict[str, int]] = None
    ) -> Dict[str, Any]:
        """Register a new model in the system.
        
        Args:
            model_id: Unique identifier (e.g., "custom-gpt4-mini")
            model_name: Display name (e.g., "Custom GPT-4 Mini")
            model_endpoint: API endpoint or identifier
            rate_limit_info: Rate limits {"daily": 100, "per_minute": 10}
        
        Returns:
            Dictionary with registration status and model info
        """
        db = SessionLocal()
        registry = get_model_registry()
        
        try:
            # === VALIDATION ===
            if not model_id or not model_name or not model_endpoint:
                return {
                    "success": False,
                    "error": "model_id, model_name, and model_endpoint are required"
                }
            
            # Check if model already exists
            existing = db.query(RegisteredModel).filter(
                RegisteredModel.model_id == model_id
            ).first()
            
            if existing:
                return {
                    "success": False,
                    "error": f"Model with id '{model_id}' already exists"
                }
            
            # Check if model is in embedding store (shouldn't happen, but safety check)
            if registry.is_model_registered(model_id):
                return {
                    "success": False,
                    "error": f"Model '{model_id}' already in embedding store"
                }
            
            # === GENERATE DEFAULT CAPABILITY EMBEDDING ===
            logger.info(f"[MODEL SERVICE] Generating default capability embedding for {model_id}")
            # Create a default balanced embedding for new models
            import numpy as np
            embedding = np.array([0.7] * 16)  # Default balanced capabilities
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            # === STORE IN DATABASE ===
            logger.info(f"[MODEL SERVICE] Storing {model_id} in database")
            new_model = RegisteredModel(
                model_id=model_id,
                model_name=model_name,
                model_endpoint=model_endpoint,
                rate_limit_info=rate_limit_info or {"daily": 100},
                is_active=True
            )
            
            db.add(new_model)
            db.commit()
            db.refresh(new_model)
            
            # === ADD TO EMBEDDING STORE ===
            logger.info(f"[MODEL SERVICE] Adding {model_id} to embedding store")
            metadata = {
                "model_name": model_name,
                "model_endpoint": model_endpoint,
                "rate_limit_info": rate_limit_info or {"daily": 100},
                "is_active": True
            }
            
            success = registry.register_model_in_embedding_store(
                model_id=model_id,
                embedding=embedding,
                metadata=metadata
            )
            
            if not success:
                # Rollback database if embedding store update failed
                db.rollback()
                return {
                    "success": False,
                    "error": "Failed to update embedding store"
                }
            
            # === INITIALIZE USAGE TRACKING ===
            logger.info(f"[MODEL SERVICE] Initializing usage tracking for {model_id}")
            tracker = get_usage_tracker()
            
            # Check if usage_data has the models structure
            if "models" in tracker.usage_data:
                # New structure from usage_tracker.py
                if model_id not in tracker.usage_data.get("models", {}):
                    if "models" not in tracker.usage_data:
                        tracker.usage_data["models"] = {}
                    tracker.usage_data["models"][model_id] = {
                        "count": 0
                    }
                    tracker._save_usage_data()
            else:
                # Old structure - direct model entries
                if model_id not in tracker.usage_data:
                    from datetime import date
                    tracker.usage_data[model_id] = {
                        "count": 0,
                        "limit": rate_limit_info.get("daily", 100) if rate_limit_info else 100,
                        "last_reset": str(date.today())
                    }
                    tracker.save_usage_data()
            
            logger.info(f"[MODEL SERVICE] ✅ Successfully registered {model_id}")
            
            return {
                "success": True,
                "message": f"Model '{model_id}' registered successfully",
                "model": new_model.to_dict(),
                "embedding_shape": embedding.shape
            }
        
        except IntegrityError as e:
            db.rollback()
            logger.error(f"[MODEL SERVICE] Database integrity error: {str(e)}")
            return {
                "success": False,
                "error": "Database integrity error - model may already exist"
            }
        
        except Exception as e:
            db.rollback()
            logger.error(f"[MODEL SERVICE] Failed to register model: {str(e)}")
            return {
                "success": False,
                "error": f"Internal error: {str(e)}"
            }
        
        finally:
            db.close()
    
    @staticmethod
    def get_all_models(include_inactive: bool = False) -> List[Dict[str, Any]]:
        """
        Get all registered models.
        
        Args:
            include_inactive: Whether to include inactive models
        
        Returns:
            List of model dictionaries
        """
        db = SessionLocal()
        try:
            query = db.query(RegisteredModel)
            if not include_inactive:
                query = query.filter(RegisteredModel.is_active == True)
            
            models = query.all()
            return [model.to_dict() for model in models]
        finally:
            db.close()
    
    @staticmethod
    def get_model(model_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific model by ID.
        
        Args:
            model_id: Model identifier
        
        Returns:
            Model dictionary or None
        """
        db = SessionLocal()
        try:
            model = db.query(RegisteredModel).filter(
                RegisteredModel.model_id == model_id
            ).first()
            
            if model:
                return model.to_dict()
            return None
        finally:
            db.close()
    
    @staticmethod
    def deactivate_model(model_id: str) -> Dict[str, Any]:
        """
        Deactivate a model (soft delete).
        
        Args:
            model_id: Model to deactivate
        
        Returns:
            Status dictionary
        """
        db = SessionLocal()
        registry = get_model_registry()
        
        try:
            model = db.query(RegisteredModel).filter(
                RegisteredModel.model_id == model_id
            ).first()
            
            if not model:
                return {
                    "success": False,
                    "error": f"Model '{model_id}' not found"
                }
            
            # Update database
            model.is_active = False
            db.commit()
            
            # Update embedding store metadata
            metadata = registry.get_model_metadata(model_id)
            if metadata:
                metadata["is_active"] = False
                registry.embedding_store.save_embeddings()
            
            logger.info(f"[MODEL SERVICE] Deactivated {model_id}")
            
            return {
                "success": True,
                "message": f"Model '{model_id}' deactivated"
            }
        
        except Exception as e:
            db.rollback()
            logger.error(f"[MODEL SERVICE] Failed to deactivate model: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
        finally:
            db.close()
    
    @staticmethod
    def delete_model(model_id: str) -> Dict[str, Any]:
        """
        Permanently delete a model.
        
        Args:
            model_id: Model to delete
        
        Returns:
            Status dictionary
        """
        db = SessionLocal()
        registry = get_model_registry()
        
        try:
            model = db.query(RegisteredModel).filter(
                RegisteredModel.model_id == model_id
            ).first()
            
            if not model:
                return {
                    "success": False,
                    "error": f"Model '{model_id}' not found"
                }
            
            # Delete from database
            db.delete(model)
            db.commit()
            
            # Remove from embedding store
            registry.unregister_model(model_id)
            
            logger.info(f"[MODEL SERVICE] Deleted {model_id}")
            
            return {
                "success": True,
                "message": f"Model '{model_id}' deleted permanently"
            }
        
        except Exception as e:
            db.rollback()
            logger.error(f"[MODEL SERVICE] Failed to delete model: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
        finally:
            db.close()
