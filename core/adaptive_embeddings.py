"""
Adaptive Embeddings

Updates model embeddings based on actual performance data.
Learns which models are truly good at which tasks.
"""

import numpy as np
from typing import Dict, Optional
from datetime import datetime

from core.performance_tracker import get_performance_tracker
from embeddings.model_embeddings import get_embedding_store
from core.utils.logger import get_logger

logger = get_logger(__name__)


class AdaptiveEmbeddings:
    """
    Adapts model embeddings based on real performance data.
    Uses exponential moving average to smoothly update capability scores.
    """
    
    # Map task types to embedding dimensions
    TASK_TYPE_TO_DIMENSION = {
        "coding": 0,
        "reasoning": 1,
        "math": 2,
        "chat": 3,
        "creative": 4,
        "multilingual": 5,
        "technical_writing": 12,
        "summarization": 13,
        "qa": 14,
        "instruction_following": 15
    }
    
    # Learning rate - how quickly to adapt (0.05 = 5% new data, 95% old data)
    LEARNING_RATE = 0.05
    
    def __init__(self):
        """Initialize adaptive embeddings system."""
        self.performance_tracker = get_performance_tracker()
        self.embedding_store = get_embedding_store()
    
    def update_embeddings_from_performance(self, min_requests: int = 10):
        """
        Update all model embeddings based on performance history.
        
        Args:
            min_requests: Minimum number of requests before updating
        """
        logger.info("Starting adaptive embedding update...")
        
        updated_count = 0
        all_stats = self.performance_tracker.get_all_model_stats()
        
        for model_id, stats in all_stats.items():
            if stats["total_requests"] < min_requests:
                logger.debug(f"Skipping {model_id} - only {stats['total_requests']} requests")
                continue
            
            # Get current embedding
            current_embedding = self.embedding_store.get_embedding(model_id)
            if np.all(current_embedding == 0):
                logger.warning(f"No embedding found for {model_id}")
                continue
            
            # Update each task-specific dimension
            new_embedding = current_embedding.copy()
            updated_dimensions = []
            
            for task_type, performance in stats["task_performance"].items():
                if task_type in self.TASK_TYPE_TO_DIMENSION:
                    dim_idx = self.TASK_TYPE_TO_DIMENSION[task_type]
                    
                    if performance["requests"] >= 3:  # Minimum sample size
                        # Calculate success rate (0.0 to 1.0)
                        success_rate = performance["successes"] / performance["requests"]
                        
                        # Apply exponential moving average
                        old_score = current_embedding[dim_idx]
                        new_score = (1 - self.LEARNING_RATE) * old_score + self.LEARNING_RATE * success_rate
                        
                        new_embedding[dim_idx] = new_score
                        updated_dimensions.append(f"{task_type}:{old_score:.3f}→{new_score:.3f}")
            
            if updated_dimensions:
                # Normalize to unit vector
                norm = np.linalg.norm(new_embedding)
                if norm > 0:
                    new_embedding = new_embedding / norm
                
                # Update embedding store
                self.embedding_store.update_embedding(model_id, new_embedding.tolist())
                
                updated_count += 1
                logger.info(
                    f"Updated {model_id}: {', '.join(updated_dimensions[:3])}"
                    + (f" +{len(updated_dimensions)-3} more" if len(updated_dimensions) > 3 else "")
                )
        
        logger.info(f"Adaptive embedding update complete: {updated_count} models updated")
        return updated_count
    
    def boost_dimension_for_model(
        self,
        model_id: str,
        dimension_name: str,
        boost_amount: float = 0.1
    ):
        """
        Manually boost a specific capability dimension for a model.
        Useful for incorporating external knowledge.
        
        Args:
            model_id: Model identifier
            dimension_name: Name of dimension (e.g., 'coding', 'math')
            boost_amount: Amount to increase (0.0 to 1.0)
        """
        if dimension_name not in self.TASK_TYPE_TO_DIMENSION:
            logger.error(f"Unknown dimension: {dimension_name}")
            return False
        
        dim_idx = self.TASK_TYPE_TO_DIMENSION[dimension_name]
        current_embedding = self.embedding_store.get_embedding(model_id)
        
        if np.all(current_embedding == 0):
            logger.error(f"No embedding found for {model_id}")
            return False
        
        # Apply boost
        new_embedding = current_embedding.copy()
        old_value = new_embedding[dim_idx]
        new_embedding[dim_idx] = min(1.0, old_value + boost_amount)
        
        # Normalize
        norm = np.linalg.norm(new_embedding)
        if norm > 0:
            new_embedding = new_embedding / norm
        
        self.embedding_store.update_embedding(model_id, new_embedding.tolist())
        
        logger.info(
            f"Boosted {model_id}.{dimension_name}: "
            f"{old_value:.3f} → {new_embedding[dim_idx]:.3f}"
        )
        return True
    
    def get_performance_drift(self, model_id: str) -> Dict[str, float]:
        """
        Calculate how much a model's performance differs from its embeddings.
        Large drift indicates embeddings need updating.
        
        Returns:
            Dictionary of task_type -> drift_amount
        """
        current_embedding = self.embedding_store.get_embedding(model_id)
        if np.all(current_embedding == 0):
            return {}
        
        capability_scores = self.performance_tracker.get_capability_scores(model_id)
        drift = {}
        
        for task_type, actual_score in capability_scores.items():
            if task_type in self.TASK_TYPE_TO_DIMENSION:
                dim_idx = self.TASK_TYPE_TO_DIMENSION[task_type]
                embedding_score = current_embedding[dim_idx]
                drift[task_type] = actual_score - embedding_score
        
        return drift
    
    def schedule_daily_update(self):
        """
        Perform daily embedding update based on accumulated performance data.
        Call this from a scheduled job or cron.
        """
        logger.info("=" * 60)
        logger.info("DAILY ADAPTIVE EMBEDDING UPDATE")
        logger.info("=" * 60)
        
        # Update embeddings
        updated = self.update_embeddings_from_performance(min_requests=10)
        
        # Report drift for monitoring
        all_stats = self.performance_tracker.get_all_model_stats()
        for model_id in all_stats.keys():
            drift = self.get_performance_drift(model_id)
            if drift:
                large_drift = {k: v for k, v in drift.items() if abs(v) > 0.2}
                if large_drift:
                    logger.warning(f"{model_id} - Large drift detected: {large_drift}")
        
        logger.info(f"Daily update complete: {updated} embeddings updated")
        logger.info("=" * 60)


# Global singleton
_adaptive_embeddings = None


def get_adaptive_embeddings() -> AdaptiveEmbeddings:
    """Get global adaptive embeddings instance."""
    global _adaptive_embeddings
    if _adaptive_embeddings is None:
        _adaptive_embeddings = AdaptiveEmbeddings()
    return _adaptive_embeddings
