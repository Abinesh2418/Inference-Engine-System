"""
Decision Agent

Stateless agent that orchestrates model selection via elimination and scoring.
Does NOT call any LLM. Does NOT execute models.
"""

from typing import Dict, List
import logging
from .elimination import EliminationFilters
from .scoring import PerformanceScorer

logger = logging.getLogger(__name__)


class DecisionAgent:
    """
    Stateless Decision Agent for model selection.
    
    Workflow:
    1. Receives candidate models (from embedding similarity search)
    2. Applies category-based elimination filters
    3. Scores remaining models using predictive performance scoring
    4. Applies threshold and cascade filtering
    5. Returns ranked model list
    
    NO LLM calls. NO model execution. Pure deterministic logic.
    """
    
    def __init__(self, usage_tracker=None):
        """
        Initialize the Decision Agent.
        
        Args:
            usage_tracker: Optional usage tracker for rate limit checks
        """
        self.elimination_filters = EliminationFilters(usage_tracker)
        self.performance_scorer = PerformanceScorer(usage_tracker)
        self.usage_tracker = usage_tracker
    
    def decide(
        self,
        candidates: List[Dict],
        prompt_length: int,
        constraints: Dict = None
    ) -> Dict:
        """
        Main decision method. Applies elimination → scoring → filtering.
        
        Args:
            candidates: List of candidate models from similarity search
                        Each candidate should have: model_id, similarity_score
            prompt_length: Estimated prompt length in tokens
            constraints: Optional dict with:
                - min_capability_threshold (float): Minimum task suitability
                - max_latency_ms (int): Maximum acceptable latency
                - max_cost_category (int): Maximum cost category (1-5)
                - scoring_weights (dict): Custom weights for performance scoring
                - score_threshold (float): Minimum performance score
                - cascade_filter (bool): Whether to apply cascade filtering
                
        Returns:
            Dictionary with:
                - ranked_models: Final ranked model list
                - eliminated_models: List of eliminated models with reasons
                - filter_stats: Statistics from elimination phase
                - decision_metadata: Additional decision context
        """
        if constraints is None:
            constraints = {}
        
        logger.info(f"DecisionAgent: Processing {len(candidates)} candidates")
        
        # Extract constraints (use defaults if not specified)
        min_capability = constraints.get("min_capability_threshold", 0.3)
        max_latency = constraints.get("max_latency_ms", 5000)  # Default: 5 seconds
        max_cost = constraints.get("max_cost_category", 5)     # Default: all categories allowed
        scoring_weights = constraints.get("scoring_weights")
        score_threshold = constraints.get("score_threshold", 0.0)
        apply_cascade = constraints.get("cascade_filter", False)
        
        # === PHASE 1: ELIMINATION ===
        elimination_result = self.elimination_filters.apply_all_filters(
            candidates=candidates,
            prompt_length=prompt_length,
            min_capability_threshold=min_capability,
            max_latency_ms=max_latency,
            max_cost_category=max_cost
        )
        
        remaining_candidates = elimination_result["remaining_candidates"]
        eliminated_models = elimination_result["eliminated"]
        filter_stats = elimination_result["filter_stats"]
        
        logger.info(f"After elimination: {len(remaining_candidates)} models remain")
        
        # If no models remain after elimination, return empty result
        if not remaining_candidates:
            logger.warning("No models passed elimination filters!")
            return {
                "ranked_models": [],
                "eliminated_models": eliminated_models,
                "filter_stats": filter_stats,
                "decision_metadata": {
                    "total_candidates": len(candidates),
                    "total_eliminated": len(eliminated_models),
                    "total_ranked": 0,
                    "warning": "All models eliminated by filters"
                }
            }
        
        # === PHASE 2: PERFORMANCE SCORING ===
        scored_models = self.performance_scorer.score_and_rank(
            candidates=remaining_candidates,
            scoring_weights=scoring_weights,
            threshold=score_threshold
        )
        
        logger.info(f"After scoring: {len(scored_models)} models scored")
        
        # === PHASE 3: CASCADE FILTERING (OPTIONAL) ===
        if apply_cascade:
            top_score_threshold = constraints.get("cascade_top_score_threshold", 0.8)
            score_gap_threshold = constraints.get("cascade_score_gap_threshold", 0.15)
            
            scored_models = self.performance_scorer.apply_cascade_filter(
                ranked_models=scored_models,
                top_score_threshold=top_score_threshold,
                score_gap_threshold=score_gap_threshold
            )
            
            logger.info(f"After cascade filter: {len(scored_models)} models remain")
        
        # === BUILD RESULT ===
        decision_metadata = {
            "total_candidates": len(candidates),
            "total_eliminated": len(eliminated_models),
            "total_ranked": len(scored_models),
            "filters_applied": list(filter_stats.keys()),
            "scoring_weights": scoring_weights or {
                "task_alignment": 0.40,
                "reliability": 0.25,
                "quality": 0.20,
                "speed": 0.10,
                "cost": 0.05
            },
            "cascade_filter_applied": apply_cascade
        }
        
        return {
            "ranked_models": scored_models,
            "eliminated_models": eliminated_models,
            "filter_stats": filter_stats,
            "decision_metadata": decision_metadata
        }
    
    def explain_decision(self, decision_result: Dict) -> str:
        """
        Generate a human-readable explanation of the decision.
        
        Args:
            decision_result: Result from decide() method
            
        Returns:
            Explanation string
        """
        ranked = decision_result["ranked_models"]
        eliminated = decision_result["eliminated_models"]
        metadata = decision_result["decision_metadata"]
        
        explanation = f"Decision Agent processed {metadata['total_candidates']} candidates.\n"
        explanation += f"Eliminated {metadata['total_eliminated']} models via filters.\n"
        explanation += f"Ranked {metadata['total_ranked']} models by performance score.\n\n"
        
        if ranked:
            explanation += "Top 3 Models:\n"
            for i, model in enumerate(ranked[:3], 1):
                explanation += f"  {i}. {model['model_id']} (score: {model['performance_score']:.3f})\n"
        else:
            explanation += "No models available after filtering.\n"
        
        if eliminated:
            explanation += f"\nEliminated Models:\n"
            for item in eliminated[:5]:  # Show first 5
                explanation += f"  - {item['model_id']}: {item['reason']}\n"
        
        return explanation


# Global singleton instance
_decision_agent = None


def get_decision_agent(usage_tracker=None) -> DecisionAgent:
    """Get the global decision agent instance."""
    global _decision_agent
    if _decision_agent is None:
        _decision_agent = DecisionAgent(usage_tracker)
    elif usage_tracker is not None and _decision_agent.usage_tracker is None:
        # Update tracker if it was previously None
        _decision_agent.usage_tracker = usage_tracker
        _decision_agent.elimination_filters.usage_tracker = usage_tracker
        _decision_agent.performance_scorer.usage_tracker = usage_tracker
    return _decision_agent
