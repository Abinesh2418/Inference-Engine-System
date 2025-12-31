"""
Performance Tracker

Tracks model performance metrics to enable learning and adaptation.
Stores success rates, latency, task type performance, and enables feedback loops.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np

from core.utils.logger import get_logger

logger = get_logger(__name__)


class PerformanceTracker:
    """
    Tracks model performance across different task types and metrics.
    Enables adaptive learning by recording successes/failures.
    """
    
    def __init__(self, data_file: str = "model_limit/performance_data.json"):
        """Initialize performance tracker with persistent storage."""
        self.data_file = Path(data_file)
        self.data = self._load_data()
        
    def _load_data(self) -> Dict:
        """Load performance data from file."""
        if self.data_file.exists():
            try:
                with open(self.data_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading performance data: {e}")
                return self._create_empty_data()
        return self._create_empty_data()
    
    def _create_empty_data(self) -> Dict:
        """Create empty performance data structure."""
        return {
            "version": "1.0",
            "last_updated": datetime.now().isoformat(),
            "models": {},  # model_id -> metrics
            "task_types": {},  # task_type -> model_id -> metrics
            "daily_stats": {}  # date -> overall stats
        }
    
    def _save_data(self):
        """Save performance data to file."""
        try:
            self.data["last_updated"] = datetime.now().isoformat()
            self.data_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.data_file, 'w') as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving performance data: {e}")
    
    def record_request(
        self,
        model_id: str,
        task_type: str,
        success: bool,
        latency: float,
        error_type: Optional[str] = None,
        prompt_length: int = 0
    ):
        """
        Record a model inference request with outcome.
        
        Args:
            model_id: Model identifier
            task_type: Type of task (coding, math, chat, etc.)
            success: Whether request succeeded
            latency: Response time in milliseconds
            error_type: Type of error if failed
            prompt_length: Length of prompt in tokens
        """
        # Initialize model data if needed
        if model_id not in self.data["models"]:
            self.data["models"][model_id] = {
                "total_requests": 0,
                "successful_requests": 0,
                "failed_requests": 0,
                "total_latency": 0.0,
                "latencies": [],
                "errors": {},
                "task_performance": {}
            }
        
        model_data = self.data["models"][model_id]
        
        # Update overall stats
        model_data["total_requests"] += 1
        if success:
            model_data["successful_requests"] += 1
        else:
            model_data["failed_requests"] += 1
            if error_type:
                model_data["errors"][error_type] = model_data["errors"].get(error_type, 0) + 1
        
        # Track latency (keep last 100)
        model_data["total_latency"] += latency
        model_data["latencies"].append(latency)
        if len(model_data["latencies"]) > 100:
            model_data["latencies"] = model_data["latencies"][-100:]
        
        # Update task-specific performance
        if task_type not in model_data["task_performance"]:
            model_data["task_performance"][task_type] = {
                "requests": 0,
                "successes": 0,
                "failures": 0,
                "avg_latency": 0.0
            }
        
        task_perf = model_data["task_performance"][task_type]
        task_perf["requests"] += 1
        if success:
            task_perf["successes"] += 1
        else:
            task_perf["failures"] += 1
        
        # Update average latency for task
        prev_avg = task_perf["avg_latency"]
        n = task_perf["requests"]
        task_perf["avg_latency"] = (prev_avg * (n - 1) + latency) / n
        
        # Track by task type globally
        if task_type not in self.data["task_types"]:
            self.data["task_types"][task_type] = {}
        if model_id not in self.data["task_types"][task_type]:
            self.data["task_types"][task_type][model_id] = {
                "success_rate": 0.0,
                "avg_latency": 0.0,
                "count": 0
            }
        
        task_data = self.data["task_types"][task_type][model_id]
        task_data["count"] += 1
        success_rate = task_perf["successes"] / task_perf["requests"]
        task_data["success_rate"] = success_rate
        task_data["avg_latency"] = task_perf["avg_latency"]
        
        # Update daily stats
        today = datetime.now().strftime("%Y-%m-%d")
        if today not in self.data["daily_stats"]:
            self.data["daily_stats"][today] = {
                "total_requests": 0,
                "successful_requests": 0,
                "failed_requests": 0
            }
        
        daily = self.data["daily_stats"][today]
        daily["total_requests"] += 1
        if success:
            daily["successful_requests"] += 1
        else:
            daily["failed_requests"] += 1
        
        self._save_data()
        
        logger.info(
            f"Recorded: {model_id} - {task_type} - "
            f"{'SUCCESS' if success else 'FAILURE'} - {latency:.0f}ms"
        )
    
    def get_model_success_rate(self, model_id: str, task_type: Optional[str] = None) -> float:
        """Get success rate for a model (optionally filtered by task type)."""
        if model_id not in self.data["models"]:
            return 0.5  # Default for unknown models
        
        model_data = self.data["models"][model_id]
        
        if task_type and task_type in model_data["task_performance"]:
            task_perf = model_data["task_performance"][task_type]
            if task_perf["requests"] > 0:
                return task_perf["successes"] / task_perf["requests"]
        
        # Overall success rate
        if model_data["total_requests"] > 0:
            return model_data["successful_requests"] / model_data["total_requests"]
        
        return 0.5
    
    def get_model_avg_latency(self, model_id: str, task_type: Optional[str] = None) -> float:
        """Get average latency for a model (optionally filtered by task type)."""
        if model_id not in self.data["models"]:
            return 1000.0  # Default
        
        model_data = self.data["models"][model_id]
        
        if task_type and task_type in model_data["task_performance"]:
            return model_data["task_performance"][task_type]["avg_latency"]
        
        if model_data["total_requests"] > 0:
            return model_data["total_latency"] / model_data["total_requests"]
        
        return 1000.0
    
    def get_task_type_rankings(self, task_type: str) -> List[Tuple[str, float]]:
        """Get models ranked by success rate for a specific task type."""
        if task_type not in self.data["task_types"]:
            return []
        
        rankings = []
        for model_id, stats in self.data["task_types"][task_type].items():
            if stats["count"] >= 5:  # Minimum 5 requests for reliable ranking
                rankings.append((model_id, stats["success_rate"]))
        
        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings
    
    def get_capability_scores(self, model_id: str) -> Dict[str, float]:
        """
        Get capability scores for a model based on performance history.
        Returns scores for each task type (0.0 to 1.0).
        """
        if model_id not in self.data["models"]:
            return {}
        
        model_data = self.data["models"][model_id]
        scores = {}
        
        for task_type, perf in model_data["task_performance"].items():
            if perf["requests"] >= 3:  # Minimum sample size
                success_rate = perf["successes"] / perf["requests"]
                scores[task_type] = success_rate
        
        return scores
    
    def get_all_model_stats(self) -> Dict[str, Dict]:
        """Get statistics for all models."""
        stats = {}
        for model_id, data in self.data["models"].items():
            if data["total_requests"] > 0:
                stats[model_id] = {
                    "total_requests": data["total_requests"],
                    "success_rate": data["successful_requests"] / data["total_requests"],
                    "avg_latency": data["total_latency"] / data["total_requests"],
                    "task_performance": data["task_performance"]
                }
        return stats
    
    def cleanup_old_data(self, days: int = 30):
        """Remove daily stats older than specified days."""
        cutoff_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        
        dates_to_remove = [
            date for date in self.data["daily_stats"].keys()
            if date < cutoff_date
        ]
        
        for date in dates_to_remove:
            del self.data["daily_stats"][date]
        
        if dates_to_remove:
            self._save_data()
            logger.info(f"Cleaned up {len(dates_to_remove)} old daily stats")


# Global singleton
_performance_tracker = None


def get_performance_tracker() -> PerformanceTracker:
    """Get global performance tracker instance."""
    global _performance_tracker
    if _performance_tracker is None:
        _performance_tracker = PerformanceTracker()
    return _performance_tracker
