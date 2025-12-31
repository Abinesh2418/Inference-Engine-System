from typing import Dict, Any
from fastapi.responses import JSONResponse


class ResponseFormatter:
    
    @staticmethod
    def format_success_response(result: Dict[str, Any]) -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "selected_model": result["selected_model"],
                "model_display_name": result["model_display_name"],
                "selection_reasoning": result.get("selection_reasoning", ""),
                "response": result["response"],
                "usage": result.get("usage", {}),
                "daily_usage": result.get("daily_usage", {}),
                "session_id": result.get("session_id"),
                "model_object_id": result.get("model_object_id"),
                "latency": result.get("latency")
            }
        )
    
    @staticmethod
    def format_error_response(result: Dict[str, Any]) -> JSONResponse:
        return JSONResponse(
            status_code=200,  # Still 200 for business logic errors
            content={
                "status": "error",
                "error": result.get("error", "Unknown error"),
                "message": result.get("message", ""),
                "selected_model": result.get("selected_model"),
                "model_display_name": result.get("model_display_name"),
                "current_count": result.get("current_count"),
                "limit": result.get("limit"),
                "session_id": result.get("session_id"),
                "model_object_id": result.get("model_object_id")
            }
        )
    
    @staticmethod
    def format_inference_result(result: Dict[str, Any]) -> JSONResponse:
        if "error" in result:
            return ResponseFormatter.format_error_response(result)
        else:
            return ResponseFormatter.format_success_response(result)
    
    @staticmethod
    def format_model_list(model_config: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "success",
            "models": model_config.get("models", {})
        }
    
    @staticmethod
    def format_usage_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "success",
            "date": stats.get("date"),
            "models": stats.get("models", {}),
            "summary": {
                "total_models": len(stats.get("models", {})),
                "total_requests": sum(
                    model_data.get("count", 0) 
                    for model_data in stats.get("models", {}).values()
                )
            }
        }
