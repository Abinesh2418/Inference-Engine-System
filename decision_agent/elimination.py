"""
Elimination Filters

Category-based hard filters for eliminating unsuitable models.
"""

from typing import List, Dict, Tuple, Optional
import logging

from embeddings.model_embeddings import get_embedding_store

logger = logging.getLogger(__name__)


class EliminationFilters:
    """
    Applies hard elimination filters to candidate models.
    
    Each filter can eliminate models based on strict criteria:
    - Task suitability (capability threshold)
    - Prompt size / context window
    - Availability & health
    - Rate limits
    - Latency constraints
    - Cost category
    """
    
    def __init__(self, usage_tracker=None):
        """
        Initialize elimination filters.
        
        Args:
            usage_tracker: Optional usage tracker for rate limit checks
        """
        self.usage_tracker = usage_tracker
        self.embedding_store = get_embedding_store()
        
        # Default values for models without metadata
        self.default_context_window = 8192
        self.default_latency = 1000
        self.default_cost_category = 3
    
    def _get_model_context_window(self, model_id: str) -> int:
        """Get context window for a model from metadata or default."""
        metadata = self.embedding_store.metadata.get(model_id, {})
        return metadata.get("context_window", self.default_context_window)
    
    def _get_model_latency(self, model_id: str) -> int:
        """Estimate latency based on model size."""
        if "70b" in model_id.lower() or "90b" in model_id.lower():
            return 2000
        elif "32b" in model_id.lower():
            return 1500
        elif "8b" in model_id.lower() or "9b" in model_id.lower() or "7b" in model_id.lower():
            return 800
        elif "1b" in model_id.lower() or "3b" in model_id.lower():
            return 500
        return self.default_latency
    
    def _get_model_cost_category(self, model_id: str) -> int:
        """Get cost category for a model from metadata or estimate."""
        metadata = self.embedding_store.metadata.get(model_id, {})
        return metadata.get("cost_category", self._estimate_cost_category(model_id))
    
    def _estimate_cost_category(self, model_id: str) -> int:
        """Estimate cost category from model name."""
        if "1b" in model_id.lower() or "3b" in model_id.lower():
            return 1
        elif "8b" in model_id.lower() or "9b" in model_id.lower():
            return 2
        elif "32b" in model_id.lower():
            return 3
        elif "70b" in model_id.lower():
            return 4
        elif "90b" in model_id.lower():
            return 5
        return self.default_cost_category
    
    def filter_by_task_suitability(
        self, 
        candidates: List[Dict], 
        min_capability_threshold: float = 0.3
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Eliminate models with insufficient task suitability.
        
        Args:
            candidates: List of candidate models with embeddings
            min_capability_threshold: Minimum similarity score required
            
        Returns:
            Tuple of (remaining_candidates, eliminated_with_reasons)
        """
        remaining = []
        eliminated = []
        
        for candidate in candidates:
            similarity = candidate.get("similarity_score", 0.0)
            
            if similarity >= min_capability_threshold:
                remaining.append(candidate)
            else:
                eliminated.append({
                    "model_id": candidate["model_id"],
                    "reason": f"Task suitability too low (similarity: {similarity:.3f} < {min_capability_threshold})"
                })
        
        logger.info(f"Task suitability filter: {len(remaining)} passed, {len(eliminated)} eliminated")
        return remaining, eliminated
    
    def filter_by_context_window(
        self, 
        candidates: List[Dict], 
        prompt_length: int
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Eliminate models with insufficient context window for the prompt.
        
        Args:
            candidates: List of candidate models
            prompt_length: Estimated prompt length in tokens
            
        Returns:
            Tuple of (remaining_candidates, eliminated_with_reasons)
        """
        remaining = []
        eliminated = []
        
        # Add 20% buffer for safety
        required_tokens = int(prompt_length * 1.2)
        
        for candidate in candidates:
            model_id = candidate["model_id"]
            context_window = self._get_model_context_window(model_id)
            
            if context_window >= required_tokens:
                remaining.append(candidate)
            else:
                eliminated.append({
                    "model_id": model_id,
                    "reason": f"Context window too small ({context_window} tokens < {required_tokens} required)"
                })
        
        logger.info(f"Context window filter: {len(remaining)} passed, {len(eliminated)} eliminated")
        return remaining, eliminated
    
    def filter_by_availability(
        self, 
        candidates: List[Dict]
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Eliminate models that are unavailable or unhealthy.
        
        Currently assumes all Groq models are available.
        Can be extended with health checks.
        
        Args:
            candidates: List of candidate models
            
        Returns:
            Tuple of (remaining_candidates, eliminated_with_reasons)
        """
        # For now, all models are considered available
        # In the future, can add health check API calls here
        remaining = candidates
        eliminated = []
        
        logger.info(f"Availability filter: {len(remaining)} passed, {len(eliminated)} eliminated")
        return remaining, eliminated
    
    def filter_by_rate_limit(
        self, 
        candidates: List[Dict]
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Eliminate models that have exceeded their daily rate limit.
        
        Args:
            candidates: List of candidate models
            
        Returns:
            Tuple of (remaining_candidates, eliminated_with_reasons)
        """
        if self.usage_tracker is None:
            # No tracker, assume all models are available
            logger.info(f"Rate limit filter: SKIPPED (no usage tracker)")
            return candidates, []
        
        remaining = []
        eliminated = []
        
        for candidate in candidates:
            model_id = candidate["model_id"]
            
            # Check if model has exceeded daily limit using check_limit method
            limit_check = self.usage_tracker.check_limit(model_id)
            
            if limit_check["allowed"]:
                remaining.append(candidate)
            else:
                eliminated.append({
                    "model_id": model_id,
                    "reason": f"Rate limit exceeded ({limit_check['current_count']}/{limit_check['limit']} requests used)"
                })
        
        logger.info(f"Rate limit filter: {len(remaining)} passed, {len(eliminated)} eliminated")
        return remaining, eliminated
    
    def filter_by_latency_constraint(
        self, 
        candidates: List[Dict], 
        max_latency_ms: int = None
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Eliminate models that cannot meet latency requirements.
        
        Args:
            candidates: List of candidate models
            max_latency_ms: Maximum acceptable latency in milliseconds
            
        Returns:
            Tuple of (remaining_candidates, eliminated_with_reasons)
        """
        if max_latency_ms is None:
            # No latency constraint
            return candidates, []
        
        remaining = []
        eliminated = []
        
        for candidate in candidates:
            model_id = candidate["model_id"]
            estimated_latency = self._get_model_latency(model_id)
            
            if estimated_latency <= max_latency_ms:
                remaining.append(candidate)
            else:
                eliminated.append({
                    "model_id": model_id,
                    "reason": f"Latency too high ({estimated_latency}ms > {max_latency_ms}ms limit)"
                })
        
        logger.info(f"Latency constraint filter: {len(remaining)} passed, {len(eliminated)} eliminated")
        return remaining, eliminated
    
    def filter_by_cost_category(
        self, 
        candidates: List[Dict], 
        max_cost_category: int = None
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Eliminate models that exceed the cost budget.
        
        Args:
            candidates: List of candidate models
            max_cost_category: Maximum acceptable cost category (1-5)
            
        Returns:
            Tuple of (remaining_candidates, eliminated_with_reasons)
        """
        if max_cost_category is None:
            # No cost constraint
            return candidates, []
        
        remaining = []
        eliminated = []
        
        for candidate in candidates:
            model_id = candidate["model_id"]
            cost_category = self._get_model_cost_category(model_id)
            
            if cost_category <= max_cost_category:
                remaining.append(candidate)
            else:
                eliminated.append({
                    "model_id": model_id,
                    "reason": f"Cost too high (category {cost_category} > {max_cost_category} limit)"
                })
        
        logger.info(f"Cost category filter: {len(remaining)} passed, {len(eliminated)} eliminated")
        return remaining, eliminated
    
    def apply_all_filters(
        self,
        candidates: List[Dict],
        prompt_length: int,
        min_capability_threshold: float = 0.3,
        max_latency_ms: int = 5000,  # Default: 5 seconds max latency
        max_cost_category: int = 5    # Default: Allow all cost categories (1-5)
    ) -> Dict:
        """
        Apply all elimination filters in sequence.
        
        Args:
            candidates: Initial list of candidate models
            prompt_length: Estimated prompt length in tokens
            min_capability_threshold: Minimum task suitability threshold
            max_latency_ms: Maximum acceptable latency in milliseconds (default: 5000ms)
            max_cost_category: Maximum cost category allowed (1-5, default: 5 = all allowed)
            max_latency_ms: Optional maximum latency constraint
            max_cost_category: Optional maximum cost category
            
        Returns:
            Dictionary with:
                - remaining_candidates: List of models that passed all filters
                - eliminated: List of all eliminated models with reasons
                - filter_stats: Statistics for each filter
        """
        all_eliminated = []
        filter_stats = {}
        
        # Filter 1: Task Suitability
        remaining, eliminated = self.filter_by_task_suitability(
            candidates, min_capability_threshold
        )
        all_eliminated.extend(eliminated)
        filter_stats["task_suitability"] = {
            "passed": len(remaining),
            "eliminated": len(eliminated)
        }
        
        # Early exit if no candidates remain
        if not remaining:
            logger.warning("All models eliminated after task suitability filter")
            return {
                "remaining_candidates": [],
                "eliminated": all_eliminated,
                "filter_stats": filter_stats
            }
        
        # Filter 2: Context Window
        remaining, eliminated = self.filter_by_context_window(remaining, prompt_length)
        all_eliminated.extend(eliminated)
        filter_stats["context_window"] = {
            "passed": len(remaining),
            "eliminated": len(eliminated)
        }
        
        # Early exit if no candidates remain
        if not remaining:
            logger.warning("All models eliminated after context window filter")
            return {
                "remaining_candidates": [],
                "eliminated": all_eliminated,
                "filter_stats": filter_stats
            }
        
        # Filter 3: Availability
        remaining, eliminated = self.filter_by_availability(remaining)
        all_eliminated.extend(eliminated)
        filter_stats["availability"] = {
            "passed": len(remaining),
            "eliminated": len(eliminated)
        }
        
        # Early exit if no candidates remain
        if not remaining:
            logger.warning("All models eliminated after availability filter")
            return {
                "remaining_candidates": [],
                "eliminated": all_eliminated,
                "filter_stats": filter_stats
            }
        
        # Filter 4: Rate Limit
        remaining, eliminated = self.filter_by_rate_limit(remaining)
        all_eliminated.extend(eliminated)
        filter_stats["rate_limit"] = {
            "passed": len(remaining),
            "eliminated": len(eliminated)
        }
        
        # Early exit if no candidates remain
        if not remaining:
            logger.warning("All models eliminated after rate limit filter")
            return {
                "remaining_candidates": [],
                "eliminated": all_eliminated,
                "filter_stats": filter_stats
            }
        
        # Filter 5: Latency Constraint
        remaining, eliminated = self.filter_by_latency_constraint(
            remaining, max_latency_ms
        )
        all_eliminated.extend(eliminated)
        filter_stats["latency_constraint"] = {
            "passed": len(remaining),
            "eliminated": len(eliminated)
        }
        
        # Early exit if no candidates remain
        if not remaining:
            logger.warning("All models eliminated after latency constraint filter")
            return {
                "remaining_candidates": [],
                "eliminated": all_eliminated,
                "filter_stats": filter_stats
            }
        
        # Filter 6: Cost Category
        remaining, eliminated = self.filter_by_cost_category(
            remaining, max_cost_category
        )
        all_eliminated.extend(eliminated)
        filter_stats["cost_category"] = {
            "passed": len(remaining),
            "eliminated": len(eliminated)
        }
        
        return {
            "remaining_candidates": remaining,
            "eliminated": all_eliminated,
            "filter_stats": filter_stats
        }
