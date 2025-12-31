"""
Performance Scorer

Predictive performance scoring for remaining candidate models.
Uses adaptive weights learned from historical performance.
"""

from typing import List, Dict, Optional
import logging

from core.adaptive_weights import get_adaptive_weights
from core.performance_tracker import get_performance_tracker

logger = logging.getLogger(__name__)


class PerformanceScorer:
    """
    Scores remaining models based on predicted performance.
    
    Factors:
    - Task alignment (similarity score from embeddings)
    - Historical success rate (reliability)
    - Speed-quality tradeoff
    - Cost efficiency
    """
    
    def __init__(self, usage_tracker=None):
        """
        Initialize performance scorer.
        
        Args:
            usage_tracker: Optional usage tracker for historical performance data
        """
        self.usage_tracker = usage_tracker
        self.adaptive_weights = get_adaptive_weights()
        self.performance_tracker = get_performance_tracker()
        
        # Default ratings (used when no historical data available)
        self.default_success_rate = 0.85
        self.default_quality = 3
        self.default_speed = 3
        self.default_cost_efficiency = 3
    
    def calculate_performance_score(
        self,
        candidate: Dict,
        weight_task_alignment: float = 0.40,
        weight_reliability: float = 0.25,
        weight_quality: float = 0.20,
        weight_speed: float = 0.10,
        weight_cost: float = 0.05,
        task_type: Optional[str] = None
    ) -> float:
        """
        Calculate a composite performance score for a candidate model.
        
        Args:
            candidate: Candidate model dictionary with model_id and similarity_score
            weight_task_alignment: Weight for task alignment (embedding similarity)
            weight_reliability: Weight for historical success rate
            weight_quality: Weight for output quality
            weight_speed: Weight for response speed
            weight_cost: Weight for cost efficiency
            task_type: Optional task type for performance lookup
            
        Returns:
            Composite performance score (0-1)
        """
        model_id = candidate["model_id"]
        
        # Factor 1: Task Alignment (from embedding similarity)
        task_alignment = candidate.get("similarity_score", 0.5)
        
        # Factor 2: Reliability (from performance tracker or default)
        reliability = self.performance_tracker.get_model_success_rate(model_id, task_type)
        
        # Factor 3: Quality (from performance history or default)
        # Higher quality for models with better success rates
        if reliability > 0.9:
            quality = 1.0
        elif reliability > 0.8:
            quality = 0.8
        elif reliability > 0.7:
            quality = 0.6
        else:
            quality = self.default_quality / 5.0
        
        # Factor 4: Speed (from average latency or default)
        avg_latency = self.performance_tracker.get_model_avg_latency(model_id, task_type)
        # Normalize latency: 500ms=1.0 (fast), 5000ms=0.0 (slow)
        if avg_latency > 0:
            speed = max(0.0, min(1.0, 1.0 - (avg_latency - 500) / 4500))
        else:
            speed = self.default_speed / 5.0
        
        # Factor 5: Cost Efficiency (estimated from model size/type)
        # Smaller models = more efficient
        if "8b" in model_id.lower() or "1b" in model_id.lower():
            cost = 1.0  # Very efficient
        elif "3b" in model_id.lower() or "7b" in model_id.lower() or "9b" in model_id.lower():
            cost = 0.8
        elif "32b" in model_id.lower() or "70b" in model_id.lower():
            cost = 0.4
        else:
            cost = self.default_cost_efficiency / 5.0
        
        # Weighted sum
        score = (
            task_alignment * weight_task_alignment +
            reliability * weight_reliability +
            quality * weight_quality +
            speed * weight_speed +
            cost * weight_cost
        )
        
        return min(1.0, max(0.0, score))
    
    def score_and_rank(
        self,
        candidates: List[Dict],
        scoring_weights: Dict = None,
        threshold: float = 0.0,
        task_type: Optional[str] = None
    ) -> List[Dict]:
        """
        Score and rank candidate models.
        
        Args:
            candidates: List of candidate model dictionaries
            scoring_weights: Optional custom weights (if None, uses adaptive weights)
            threshold: Minimum score threshold
            task_type: Task type for adaptive weight selection
            
        Returns:
            Ranked list of candidates with scores
        """
        # Get adaptive weights if not provided
        if scoring_weights is None:
            scoring_weights = self.adaptive_weights.get_weights(task_type)
        
        scored_candidates = []
        
        for candidate in candidates:
            score = self.calculate_performance_score(
                candidate,
                weight_task_alignment=scoring_weights.get("task_alignment", 0.35),
                weight_reliability=scoring_weights.get("reliability", 0.25),
                weight_quality=scoring_weights.get("quality", 0.20),
                weight_speed=scoring_weights.get("speed", 0.10),
                weight_cost=scoring_weights.get("cost_efficiency", 0.10),
                task_type=task_type
            )
            
            if score >= threshold:
                scored_candidates.append({
                    **candidate,
                    "performance_score": score
                })
        
        # Sort by performance score (descending)
        scored_candidates.sort(key=lambda x: x["performance_score"], reverse=True)
        
        return scored_candidates
        """
        Score all candidates and return ranked list.
        
        Args:
            candidates: List of candidate models
            scoring_weights: Optional custom weights for scoring factors
            threshold: Minimum score threshold (models below are filtered out)
            
        Returns:
            Ranked list of models with performance scores (descending order)
        """
        if scoring_weights is None:
            scoring_weights = {
                "weight_task_alignment": 0.40,
                "weight_reliability": 0.25,
                "weight_quality": 0.20,
                "weight_speed": 0.10,
                "weight_cost": 0.05
            }
        
        scored_candidates = []
        
        for candidate in candidates:
            score = self.calculate_performance_score(candidate, **scoring_weights)
            
            if score >= threshold:
                scored_candidates.append({
                    "model_id": candidate["model_id"],
                    "performance_score": score,
                    "similarity_score": candidate.get("similarity_score", 0.0),
                    "breakdown": {
                        "task_alignment": candidate.get("similarity_score", 0.5),
                        "reliability": self.success_rates.get(candidate["model_id"], 0.8),
                        "quality": self.quality_ratings.get(candidate["model_id"], 3) / 5.0,
                        "speed": self.speed_ratings.get(candidate["model_id"], 3) / 5.0,
                        "cost_efficiency": self.cost_efficiency.get(candidate["model_id"], 3) / 5.0
                    }
                })
        
        # Sort by performance score (descending)
        scored_candidates.sort(key=lambda x: x["performance_score"], reverse=True)
        
        logger.info(f"Scored and ranked {len(scored_candidates)} models")
        return scored_candidates
    
    def apply_cascade_filter(
        self,
        ranked_models: List[Dict],
        top_score_threshold: float = 0.8,
        score_gap_threshold: float = 0.15
    ) -> List[Dict]:
        """
        Apply cascade filtering to reduce the ranked list.
        
        Only keep models that:
        1. Have score >= top_score_threshold, OR
        2. Are within score_gap_threshold of the top model
        
        Args:
            ranked_models: List of models sorted by performance score
            top_score_threshold: Absolute score threshold for inclusion
            score_gap_threshold: Maximum score gap from top model
            
        Returns:
            Filtered ranked list
        """
        if not ranked_models:
            return []
        
        top_score = ranked_models[0]["performance_score"]
        filtered = []
        
        for model in ranked_models:
            score = model["performance_score"]
            
            # Include if score is high enough OR close to top model
            if score >= top_score_threshold or (top_score - score) <= score_gap_threshold:
                filtered.append(model)
        
        logger.info(f"Cascade filter: Kept {len(filtered)}/{len(ranked_models)} models")
        return filtered