import json
import os
from datetime import datetime, date
from typing import Dict, Any, Optional
from pathlib import Path


class UsageTracker:
    
    def __init__(self, storage_path: str = "model_limit/usage_data.json", daily_limit: int = 3):
        self.storage_path = storage_path
        self.daily_limit = daily_limit
        self.usage_data = self._load_usage_data()
    
    def _load_usage_data(self) -> Dict[str, Any]:
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, 'r') as f:
                    data = json.load(f)
                    
                # Check if data is from today, otherwise reset
                today = str(date.today())
                if data.get("date") != today:
                    return self._create_empty_usage_data()
                    
                return data
            except (json.JSONDecodeError, IOError):
                return self._create_empty_usage_data()
        else:
            return self._create_empty_usage_data()
    
    def _create_empty_usage_data(self) -> Dict[str, Any]:
        today = str(date.today())
        return {
            "date": today,
            "models": {}
        }
    
    def _save_usage_data(self):
        try:
            with open(self.storage_path, 'w') as f:
                json.dump(self.usage_data, f, indent=2)
        except IOError as e:
            print(f"Error saving usage data: {e}")
    
    def check_limit(self, model_name: str) -> Dict[str, Any]:
        # Check if we need to reset for a new day
        today = str(date.today())
        if self.usage_data.get("date") != today:
            self.usage_data = self._create_empty_usage_data()
            self._save_usage_data()
        
        # Get current count for this model
        model_data = self.usage_data["models"].get(model_name, {"count": 0})
        current_count = model_data.get("count", 0)
        
        # Check if limit reached
        if current_count >= self.daily_limit:
            return {
                "allowed": False,
                "current_count": current_count,
                "limit": self.daily_limit,
                "message": f"Daily limit reached for this model ({current_count}/{self.daily_limit}). Please come back tomorrow for further queries."
            }
        
        return {
            "allowed": True,
            "current_count": current_count,
            "limit": self.daily_limit
        }
    
    def increment_usage(self, model_name: str):
        """
        Increment usage count for a model
        
        Args:
            model_name: The model identifier
        """
        today = str(date.today())
        
        # Ensure we're tracking today's data
        if self.usage_data.get("date") != today:
            self.usage_data = self._create_empty_usage_data()
        
        # Initialize model entry if it doesn't exist
        if model_name not in self.usage_data["models"]:
            self.usage_data["models"][model_name] = {
                "count": 0,
                "last_reset": today
            }
        
        # Increment count
        self.usage_data["models"][model_name]["count"] += 1
        
        # Save to file
        self._save_usage_data()
    
    def get_usage_stats(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get usage statistics
        
        Args:
            model_name: Optional - get stats for specific model, or all if None
            
        Returns:
            Dictionary with usage statistics
        """
        today = str(date.today())
        
        # Check if we need to reset
        if self.usage_data.get("date") != today:
            self.usage_data = self._create_empty_usage_data()
        
        if model_name:
            model_data = self.usage_data["models"].get(model_name, {"count": 0})
            return {
                "model": model_name,
                "count": model_data.get("count", 0),
                "limit": self.daily_limit,
                "remaining": self.daily_limit - model_data.get("count", 0),
                "date": self.usage_data["date"]
            }
        else:
            return {
                "date": self.usage_data["date"],
                "daily_limit": self.daily_limit,
                "models": self.usage_data["models"]
            }
    
    def reset_all_usage(self):
        self.usage_data = self._create_empty_usage_data()
        self._save_usage_data()


# Global singleton instance
_tracker_instance = None


def get_usage_tracker(daily_limit: int = 3) -> UsageTracker:
    """
    Get or create the global UsageTracker instance
    
    Args:
        daily_limit: Daily request limit per model
        
    Returns:
        UsageTracker instance
    """
    global _tracker_instance
    if _tracker_instance is None:
        _tracker_instance = UsageTracker(daily_limit=daily_limit)
    return _tracker_instance
