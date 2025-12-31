"""
Adaptive Weights

Learns optimal scoring weights based on successful requests.
Adapts weights per task type to maximize success rates.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from collections import defaultdict

from core.performance_tracker import get_performance_tracker
from core.utils.logger import get_logger

logger = get_logger(__name__)


class AdaptiveWeights:
    """
    Adapts scoring weights based on what actually leads to successful requests.
    Uses simple statistical analysis to find optimal weights per task type.
    """
    
    DEFAULT_WEIGHTS = {
        "task_alignment": 0.35,
        "reliability": 0.25,
        "quality": 0.20,
        "speed": 0.10,
        "cost_efficiency": 0.10
    }
    
    def __init__(self, weights_file: str = "model_limit/adaptive_weights.json"):
        """Initialize adaptive weights system."""
        self.weights_file = Path(weights_file)
        self.performance_tracker = get_performance_tracker()
        self.weights_data = self._load_weights()
    
    def _load_weights(self) -> Dict:
        """Load learned weights from file."""
        if self.weights_file.exists():
            try:
                with open(self.weights_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading weights: {e}")
                return self._create_default_weights()
        return self._create_default_weights()
    
    def _create_default_weights(self) -> Dict:
        """Create default weights structure."""
        return {
            "version": "1.0",
            "last_updated": datetime.now().isoformat(),
            "global": self.DEFAULT_WEIGHTS.copy(),
            "by_task_type": {},  # task_type -> weights
            "learning_history": []  # Track weight changes over time
        }
    
    def _save_weights(self):
        """Save weights to file."""
        try:
            self.weights_data["last_updated"] = datetime.now().isoformat()
            self.weights_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.weights_file, 'w') as f:
                json.dump(self.weights_data, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving weights: {e}")
    
    def get_weights(self, task_type: Optional[str] = None) -> Dict[str, float]:
        """
        Get scoring weights for a task type.
        Falls back to global weights if task-specific not available.
        
        Args:
            task_type: Type of task (coding, math, chat, etc.)
            
        Returns:
            Dictionary of weight_name -> weight_value
        """
        if task_type and task_type in self.weights_data["by_task_type"]:
            learned_weights = self.weights_data["by_task_type"][task_type]
            # Ensure we have all required keys
            weights = self.DEFAULT_WEIGHTS.copy()
            weights.update(learned_weights)
            return weights
        
        return self.weights_data["global"].copy()
    
    def learn_weights_from_performance(self, min_samples: int = 20):
        """
        Analyze performance data to learn optimal weights per task type.
        
        Uses correlation analysis: which factors (speed, reliability, etc.)
        correlate most with success for each task type?
        
        Args:
            min_samples: Minimum number of samples per task type
        """
        logger.info("Learning optimal weights from performance data...")
        
        all_stats = self.performance_tracker.get_all_model_stats()
        task_performance = defaultdict(list)
        
        # Collect performance data by task type
        for model_id, stats in all_stats.items():
            for task_type, perf in stats["task_performance"].items():
                if perf["requests"] >= 5:  # Minimum per model
                    success_rate = perf["successes"] / perf["requests"]
                    avg_latency = perf["avg_latency"]
                    
                    # Normalize latency to 0-1 scale (lower is better)
                    # Assume 5000ms = 0.0, 500ms = 1.0
                    speed_score = max(0.0, min(1.0, 1.0 - (avg_latency - 500) / 4500))
                    
                    task_performance[task_type].append({
                        "model_id": model_id,
                        "success_rate": success_rate,
                        "speed_score": speed_score,
                        "reliability": success_rate,  # Proxy
                        "requests": perf["requests"]
                    })
        
        # Analyze each task type
        updated_count = 0
        for task_type, samples in task_performance.items():
            if len(samples) < min_samples:
                logger.debug(f"Skipping {task_type} - only {len(samples)} samples")
                continue
            
            # Calculate correlations
            weights = self._calculate_optimal_weights(task_type, samples)
            
            if weights:
                old_weights = self.weights_data["by_task_type"].get(
                    task_type,
                    self.DEFAULT_WEIGHTS.copy()
                )
                
                # Apply smoothing - don't change weights too drastically
                smoothed_weights = {}
                for key in self.DEFAULT_WEIGHTS.keys():
                    old_val = old_weights.get(key, self.DEFAULT_WEIGHTS[key])
                    new_val = weights.get(key, old_val)
                    # 70% old, 30% new
                    smoothed_weights[key] = 0.7 * old_val + 0.3 * new_val
                
                # Normalize to sum to 1.0
                total = sum(smoothed_weights.values())
                smoothed_weights = {k: v/total for k, v in smoothed_weights.items()}
                
                self.weights_data["by_task_type"][task_type] = smoothed_weights
                updated_count += 1
                
                logger.info(
                    f"Updated {task_type} weights: "
                    f"task_alignment={smoothed_weights['task_alignment']:.2f}, "
                    f"reliability={smoothed_weights['reliability']:.2f}, "
                    f"speed={smoothed_weights['speed']:.2f}"
                )
                
                # Record in history
                self.weights_data["learning_history"].append({
                    "timestamp": datetime.now().isoformat(),
                    "task_type": task_type,
                    "weights": smoothed_weights,
                    "sample_size": len(samples)
                })
        
        # Trim history to last 50 entries
        if len(self.weights_data["learning_history"]) > 50:
            self.weights_data["learning_history"] = self.weights_data["learning_history"][-50:]
        
        self._save_weights()
        logger.info(f"Weight learning complete: {updated_count} task types updated")
        return updated_count
    
    def _calculate_optimal_weights(
        self,
        task_type: str,
        samples: List[Dict]
    ) -> Optional[Dict[str, float]]:
        """
        Calculate optimal weights based on what correlates with success.
        
        Simple heuristic approach:
        - If fast models succeed more → increase speed weight
        - If reliable models succeed more → increase reliability weight
        """
        if len(samples) < 5:
            return None
        
        # Sort by success rate
        samples.sort(key=lambda x: x["success_rate"], reverse=True)
        
        # Top 30% vs bottom 30%
        top_n = max(1, len(samples) // 3)
        top_performers = samples[:top_n]
        bottom_performers = samples[-top_n:]
        
        # Calculate average characteristics
        top_speed = np.mean([s["speed_score"] for s in top_performers])
        bottom_speed = np.mean([s["speed_score"] for s in bottom_performers])
        
        top_reliability = np.mean([s["reliability"] for s in top_performers])
        bottom_reliability = np.mean([s["reliability"] for s in bottom_performers])
        
        # Determine which factors matter most
        speed_importance = abs(top_speed - bottom_speed)
        reliability_importance = abs(top_reliability - bottom_reliability)
        
        # Adjust weights based on importance
        # For coding/reasoning: task_alignment matters most
        # For chat/simple: speed matters more
        # For production: reliability matters most
        
        if task_type in ["coding", "reasoning", "math"]:
            # Technical tasks - alignment and quality matter
            weights = {
                "task_alignment": 0.40,
                "reliability": 0.25,
                "quality": 0.20,
                "speed": 0.10,
                "cost_efficiency": 0.05
            }
        elif task_type in ["chat", "qa"]:
            # Interactive tasks - speed matters
            weights = {
                "task_alignment": 0.25,
                "reliability": 0.20,
                "quality": 0.15,
                "speed": 0.30,
                "cost_efficiency": 0.10
            }
        elif task_type in ["creative", "technical_writing"]:
            # Creative tasks - quality matters
            weights = {
                "task_alignment": 0.30,
                "reliability": 0.20,
                "quality": 0.35,
                "speed": 0.10,
                "cost_efficiency": 0.05
            }
        else:
            # Default balanced
            weights = self.DEFAULT_WEIGHTS.copy()
        
        # Fine-tune based on observed correlations
        if speed_importance > 0.2:
            # Speed is important for this task
            weights["speed"] = min(0.35, weights["speed"] + 0.10)
            weights["task_alignment"] -= 0.10
        
        if reliability_importance > 0.2:
            # Reliability is important
            weights["reliability"] = min(0.40, weights["reliability"] + 0.10)
            weights["cost_efficiency"] -= 0.05
            weights["speed"] -= 0.05
        
        # Normalize
        total = sum(weights.values())
        weights = {k: v/total for k, v in weights.items()}
        
        return weights
    
    def manual_adjust_weight(
        self,
        weight_name: str,
        new_value: float,
        task_type: Optional[str] = None
    ):
        """
        Manually adjust a specific weight.
        
        Args:
            weight_name: Name of weight (task_alignment, reliability, etc.)
            new_value: New value (will be normalized with others)
            task_type: Task type to adjust, or None for global
        """
        if weight_name not in self.DEFAULT_WEIGHTS:
            logger.error(f"Unknown weight: {weight_name}")
            return False
        
        if task_type:
            if task_type not in self.weights_data["by_task_type"]:
                self.weights_data["by_task_type"][task_type] = self.DEFAULT_WEIGHTS.copy()
            weights = self.weights_data["by_task_type"][task_type]
        else:
            weights = self.weights_data["global"]
        
        weights[weight_name] = max(0.0, min(1.0, new_value))
        
        # Normalize to sum to 1.0
        total = sum(weights.values())
        for key in weights:
            weights[key] = weights[key] / total
        
        self._save_weights()
        logger.info(f"Manually adjusted {weight_name} to {new_value:.2f}")
        return True
    
    def schedule_weekly_learning(self):
        """
        Perform weekly weight learning based on accumulated data.
        Call this from a scheduled job or cron.
        """
        logger.info("=" * 60)
        logger.info("WEEKLY ADAPTIVE WEIGHT LEARNING")
        logger.info("=" * 60)
        
        updated = self.learn_weights_from_performance(min_samples=20)
        
        logger.info(f"Weekly learning complete: {updated} task types updated")
        logger.info("=" * 60)


# Global singleton
_adaptive_weights = None


def get_adaptive_weights() -> AdaptiveWeights:
    """Get global adaptive weights instance."""
    global _adaptive_weights
    if _adaptive_weights is None:
        _adaptive_weights = AdaptiveWeights()
    return _adaptive_weights
