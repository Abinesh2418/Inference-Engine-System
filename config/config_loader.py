"""
Configuration loader and manager
"""
import json
from pathlib import Path
from typing import Dict, Any


class ConfigLoader:
    """
    Handles loading and managing configuration files
    """
    
    @staticmethod
    def load_model_config() -> Dict[str, Any]:
        """
        Load model configuration from JSON file
        
        Returns:
            Dictionary containing model configurations
        """
        config_path = Path(__file__).parent.parent / "config" / "model_config.json"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Model config not found at {config_path}")
        
        with open(config_path, "r") as f:
            return json.load(f)
    
    @staticmethod
    def validate_config(config: Dict[str, Any]) -> bool:
        """
        Validate the model configuration structure
        
        Args:
            config: Configuration dictionary to validate
            
        Returns:
            True if valid, raises exception otherwise
        """
        if "models" not in config:
            raise ValueError("Config must contain 'models' key")
        
        for model_name, model_info in config["models"].items():
            if "accuracy" not in model_info:
                raise ValueError(f"Model {model_name} missing 'accuracy' field")
            if "capabilities" not in model_info:
                raise ValueError(f"Model {model_name} missing 'capabilities' field")
        
        return True
