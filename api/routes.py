from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from models.schemas import InferenceRequest
from services.inference_service import get_inference_service
from services.response_formatter import ResponseFormatter

router = APIRouter()


@router.post("/infer")
async def infer(request: InferenceRequest):
    """
    Main inference endpoint.
    
    Uses embedding-based similarity search + Decision Agent architecture.
    No agent_type parameter needed - single Decision Agent handles all requests.
    """
    try:
        inference_service = get_inference_service(daily_limit=100)
        
        result = inference_service.execute_inference(
            prompt=request.prompt,
            user_id=request.user_id,
            session_id=request.session_id
        )
        
        # Format and return response
        return ResponseFormatter.format_inference_result(result)
        
    except Exception as e:
        print(f"[ERROR in /infer route]: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


@router.get("/models")
async def list_models():
    try:
        model_config = config.get_model_config()
        
        if not model_config:
            raise HTTPException(
                status_code=500, 
                detail="Model configuration not loaded"
            )
        
        return ResponseFormatter.format_model_list(model_config)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error loading models: {str(e)}"
        )


@router.get("/usage")
async def get_usage_stats():
    """
    Get current usage statistics for all models
    Shows how many requests each model has served today
    """
    try:
        tracker = get_usage_tracker(daily_limit=3)
        stats = tracker.get_usage_stats()
        
        return ResponseFormatter.format_usage_stats(stats)
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving usage stats: {str(e)}"
        )
