from typing import Dict, Any, List, Optional
from datetime import datetime
import time

from core.clients.groq_client import get_groq_client
from core.tracking.usage_tracker import get_usage_tracker
from core.utils.logger import InferenceLogger


class FallbackHandler:
    
    def __init__(self, daily_limit: int = 100):
        self.groq_client = get_groq_client()
        self.tracker = get_usage_tracker(daily_limit=daily_limit)
        self.daily_limit = daily_limit
    
    def _check_model_limit(self, model_id: str) -> Dict[str, Any]:
        limit_check = self.tracker.check_limit(model_id)
        
        if not limit_check["allowed"]:
            InferenceLogger.usage_limit_exceeded(model_id, limit_check["limit"])
            return {
                "allowed": False,
                "current_count": limit_check["current_count"],
                "limit": limit_check["limit"],
                "message": f"Daily limit ({limit_check['limit']}) reached for {model_id}"
            }
        
        InferenceLogger.usage_check(model_id, limit_check["current_count"], limit_check["limit"])
        return {
            "allowed": True,
            "current_count": limit_check["current_count"],
            "limit": limit_check["limit"]
        }
    
    def _execute_model(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        InferenceLogger.execution_started(model_id)
        
        try:
            result = self.groq_client.generate_response(
                model=model_id,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            if result["success"]:
                return {
                    "success": True,
                    "response": result["response"],
                    "usage": result["usage"]
                }
            else:
                InferenceLogger.execution_failed(result['error'])
                return {
                    "success": False,
                    "error": result["error"]
                }
                
        except Exception as e:
            InferenceLogger.execution_failed(str(e))
            return {
                "success": False,
                "error": f"Execution exception: {str(e)}"
            }
    
    def execute_with_fallback(
        self,
        ranked_models: List[Dict[str, Any]],
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.7
    ) -> Dict[str, Any]:
        if not ranked_models:
            return {
                "success": False,
                "error": "No models available for execution",
                "failure_type": "no_models",
                "attempted_models": []
            }
        
        # Track attempted model IDs for error reporting
        attempted_models = []
        
        # Iterate through ranked models
        for index, model_entry in enumerate(ranked_models):
            model_id = model_entry["model_id"]
            # Use model_id as display name if not provided
            display_name = model_entry.get("display_name", model_id)
            
            InferenceLogger.info(f"\n[Attempt {index + 1}/{len(ranked_models)}] Trying: {display_name}")
            attempted_models.append(model_id)
            
            # Step 1: Check usage limits
            limit_check = self._check_model_limit(model_id)
            
            if not limit_check["allowed"]:
                # Model limit exceeded - continue to next model
                InferenceLogger.error(
                    f"✗ Model {index + 1} FAILED: {display_name} - "
                    f"Usage limit exceeded ({limit_check['current_count']}/{limit_check['limit']})"
                )
                if index + 1 < len(ranked_models):
                    InferenceLogger.info(f"→ Falling back to next model...")
                continue
            
            # Step 2: Attempt execution
            execution_result = self._execute_model(model_id, prompt, max_tokens, temperature)
            
            if execution_result["success"]:
                # SUCCESS - Stop fallback chain and return result
                # Track usage for successful model
                self.tracker.increment_usage(model_id)
                
                InferenceLogger.info(
                    f"\u2713 Model {index + 1} SUCCESS: {display_name} responded successfully"
                )
                InferenceLogger.info(f"{'='*60}\\n")
                
                return {
                    "success": True,
                    "model_id": model_id,
                    "display_name": display_name,
                    "response": execution_result["response"],
                    "usage": execution_result["usage"],
                    "attempt_index": index,
                    "fallback_used": index > 0  # True if not the first model
                }
            else:
                # FAILURE - Continue to next model
                InferenceLogger.error(
                    f"\u2717 Model {index + 1} FAILED: {display_name} - {execution_result['error']}"
                )
                if index + 1 < len(ranked_models):
                    InferenceLogger.info(f"\u2192 Falling back to next model...")
                continue
        
        # ALL MODELS FAILED - Return error
        InferenceLogger.error(
            f"All  models failed or exceeded limits"
        )
        
        return {
            "success": False,
            "error": f"All  models failed or exceeded usage limits",
            "failure_type": "all_models_failed",
            "attempted_models": attempted_models
        }


# Global fallback handler instance
_fallback_handler = None


def get_fallback_handler(daily_limit: int = 100) -> FallbackHandler:
    global _fallback_handler
    if _fallback_handler is None:
        _fallback_handler = FallbackHandler(daily_limit=daily_limit)
    return _fallback_handler
