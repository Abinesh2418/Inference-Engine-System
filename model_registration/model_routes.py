"""
Model Registration API Routes

Provides REST API endpoints for dynamic model registration.
"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, validator

from model_registration.model_service import ModelService

# Create router
router = APIRouter(prefix="/models")


# === REQUEST/RESPONSE MODELS ===

class ModelRegistrationRequest(BaseModel):
    """Request model for registering a new model."""
    model_config = {"protected_namespaces": ()}
    
    model_name: str = Field(..., description="Display name of the model", example="Custom GPT-4 Mini")
    model_endpoint: str = Field(..., description="API endpoint or identifier", example="https://api.example.com/v1/chat")
    rate_limit_info: Optional[dict] = Field(
        default={"daily": 100},
        description="Rate limit configuration",
        example={"daily": 100, "per_minute": 10}
    )


class ModelRegistrationResponse(BaseModel):
    """Response model for model registration."""
    
    success: bool
    message: Optional[str] = None
    error: Optional[str] = None
    model: Optional[dict] = None
    embedding_shape: Optional[tuple] = None


class ModelListResponse(BaseModel):
    """Response model for listing models."""
    
    success: bool
    models: List[dict]
    total: int


class ModelDetailResponse(BaseModel):
    """Response model for single model details."""
    
    success: bool
    model: Optional[dict] = None
    error: Optional[str] = None


class ModelStatusResponse(BaseModel):
    """Response model for model status operations."""
    
    success: bool
    message: Optional[str] = None
    error: Optional[str] = None


# === API ENDPOINTS ===

@router.post("/register", response_model=ModelRegistrationResponse, status_code=201)
async def register_model(request: ModelRegistrationRequest):
    """
    Register a new model dynamically.
    
    The model will be immediately available for:
    - Embedding-based similarity search
    - Top-K candidate selection
    - Decision Agent elimination and scoring
    - Fallback execution
    
    No application restart required.
    
    **Behavior:**
    - Generates 16-dimensional capability embedding
    - Stores model in PostgreSQL (new_model_table)
    - Adds to embedding store (saved to disk)
    - Initializes usage tracking
    
    **Example Request:**
    ```json
    {
      "model_name": "Custom Llama 3.2 11B",
      "model_endpoint": "https://api.groq.com/v1/models/llama-3.2-11b",
      "rate_limit_info": {"daily": 100, "per_minute": 10}
    }
    ```
    """
    # Generate model_id from model_name (lowercase, replace spaces with hyphens)
    model_id = request.model_name.lower().replace(" ", "-").replace("_", "-")
    
    # Register model
    result = ModelService.register_model(
        model_id=model_id,
        model_name=request.model_name,
        model_endpoint=request.model_endpoint,
        rate_limit_info=request.rate_limit_info
    )
    
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])
    
    return ModelRegistrationResponse(**result)


@router.get("/list", response_model=ModelListResponse)
async def list_models(
    include_inactive: bool = Query(False, description="Include inactive models")
):
    """
    List all registered models.
    
    Returns all models stored in the database with their metadata.
    By default, only active models are returned.
    """
    models = ModelService.get_all_models(include_inactive=include_inactive)
    
    return ModelListResponse(
        success=True,
        models=models,
        total=len(models)
    )


@router.get("/{model_id}", response_model=ModelDetailResponse)
async def get_model(model_id: str):
    """
    Get details for a specific model.
    
    Args:
        model_id: Model identifier (e.g., "custom-gpt4-mini")
    """
    model = ModelService.get_model(model_id)
    
    if not model:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    
    return ModelDetailResponse(
        success=True,
        model=model
    )


@router.post("/{model_id}/deactivate", response_model=ModelStatusResponse)
async def deactivate_model(model_id: str):
    """
    Deactivate a model (soft delete).
    
    The model will be marked as inactive but not deleted from the database.
    It will no longer participate in candidate selection.
    
    Args:
        model_id: Model identifier to deactivate
    """
    result = ModelService.deactivate_model(model_id)
    
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])
    
    return ModelStatusResponse(**result)


@router.delete("/{model_id}", response_model=ModelStatusResponse)
async def delete_model(model_id: str):
    """
    Permanently delete a model.
    
    This removes the model from:
    - PostgreSQL database
    - Embedding store
    - Usage tracking
    
    This action cannot be undone.
    
    Args:
        model_id: Model identifier to delete
    """
    result = ModelService.delete_model(model_id)
    
    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])
    
    return ModelStatusResponse(**result)
