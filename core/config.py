import json
from pathlib import Path
from typing import Dict, Any


class Config:
    
    def __init__(self):
        self.model_config = None
        self.cache_client = None
        
    def load_model_config(self) -> Dict[str, Any]:
        config_path = Path(__file__).parent.parent / "config" / "model_config.json"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Model config not found at {config_path}")
        
        with open(config_path, "r") as f:
            self.model_config = json.load(f)
        
        return self.model_config
    
    def get_model_config(self) -> Dict[str, Any]:
        if self.model_config is None:
            return self.load_model_config()
        return self.model_config


# Global config instance
config = Config()
