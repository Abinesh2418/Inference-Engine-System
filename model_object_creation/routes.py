import uuid
from typing import Optional, List
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field

from model_object_creation.database import get_db
from model_object_creation.models import ModelStatus
from model_object_creation.model_object_service import ModelObjectService


# ===== Request/Response Schemas =====

class InferenceRequest(BaseModel):
    session_id: str = Field(..., description="UUID of the chat session")
    user_input: str = Field(..., description="User's prompt/input text")
    task_type: Optional[str] = Field(None, description="Type of task (qa, generation, etc.)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "user_input": "What is machine learning?",
                "task_type": "qa"
            }
        }


class InferenceUpdateRequest(BaseModel):
    object_id: str = Field(..., description="UUID of the model object")
    selected_model: Optional[str] = Field(None, description="Model used for inference")
    status: Optional[str] = Field(None, description="Status: CREATED, RUNNING, TERMINATED, FAILED")
    recall: Optional[float] = Field(None, description="Model recall metric")
    latency: Optional[float] = Field(None, description="Response time in seconds")
    rate_limit_hit: Optional[bool] = Field(None, description="Whether rate limit was hit")
    fallback_used: Optional[bool] = Field(None, description="Whether fallback was used")
    
    class Config:
        json_schema_extra = {
            "example": {
                "object_id": "550e8400-e29b-41d4-a716-446655440001",
                "selected_model": "gpt-4",
                "status": "RUNNING",
                "latency": 1.23,
                "recall": 0.95
            }
        }


class NewChatRequest(BaseModel):
    old_session_id: str = Field(..., description="UUID of the current session to terminate")
    
    class Config:
        json_schema_extra = {
            "example": {
                "old_session_id": "550e8400-e29b-41d4-a716-446655440000"
            }
        }


class ModelObjectResponse(BaseModel):
    id: str
    session_id: str
    user_input: str
    task_type: Optional[str]
    selected_model: Optional[str]
    status: str
    rate_limit_hit: bool
    fallback_used: bool
    recall: Optional[float]
    latency: Optional[float]
    created_at: str
    terminated_at: Optional[str]


class NewChatResponse(BaseModel):
    new_session_id: str
    terminated_count: int
    message: str


# ===== Router =====

router = APIRouter(prefix="/api/model-objects")


# ===== Endpoints =====

@router.post("/create", response_model=ModelObjectResponse, status_code=status.HTTP_201_CREATED)
async def create_model_object(
    request: InferenceRequest,
    db: Session = Depends(get_db)
):
    try:
        session_uuid = uuid.UUID(request.session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session_id format. Must be a valid UUID."
        )
    
    model_obj = ModelObjectService.create_model_object(
        db=db,
        session_id=session_uuid,
        user_input=request.user_input,
        task_type=request.task_type
    )
    
    return model_obj.to_dict()


@router.put("/update", response_model=ModelObjectResponse)
async def update_model_object(
    request: InferenceUpdateRequest,
    db: Session = Depends(get_db)
):
    """
    Update model object with inference results
    
    Called after model selection and inference to update:
    - selected_model: Which LLM was used
    - status: RUNNING -> TERMINATED/FAILED
    - recall: Model performance metric
    - latency: Response time
    - rate_limit_hit: Whether rate limit was encountered
    - fallback_used: Whether fallback model was used
    """
    try:
        model_uuid = uuid.UUID(request.object_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid object_id format. Must be a valid UUID."
        )
    
    # Convert status string to enum if provided
    status_enum = None
    if request.status:
        try:
            status_enum = ModelStatus[request.status.upper()]
        except KeyError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status. Must be one of: CREATED, RUNNING, TERMINATED, FAILED"
            )
    
    model_obj = ModelObjectService.update_model_object(
        db=db,
        model_id=model_uuid,
        selected_model=request.selected_model,
        status=status_enum,
        recall=request.recall,
        latency=request.latency,
        rate_limit_hit=request.rate_limit_hit,
        fallback_used=request.fallback_used
    )
    
    if not model_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model object with id {request.object_id} not found"
        )
    
    return model_obj.to_dict()


@router.post("/terminate/{object_id}", response_model=ModelObjectResponse)
async def terminate_model_object(
    object_id: str,
    db: Session = Depends(get_db)
):
    """
    Terminate a specific model object
    Sets status=TERMINATED and records termination timestamp
    """
    try:
        model_uuid = uuid.UUID(object_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid object_id format. Must be a valid UUID."
        )
    
    model_obj = ModelObjectService.terminate_model_object(db=db, model_id=model_uuid)
    
    if not model_obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model object with id {object_id} not found"
        )
    
    return model_obj.to_dict()


@router.post("/new-chat", response_model=NewChatResponse)
async def create_new_chat(
    request: NewChatRequest,
    db: Session = Depends(get_db)
):
    """
    Handle "New Chat" button click from frontend
    
    This endpoint:
    1. Terminates all active model objects in the current session
    2. Creates a new session_id
    3. Returns the new session_id to frontend
    
    Frontend should:
    1. Call this endpoint when user clicks "New Chat"
    2. Store the new session_id
    3. Use new session_id for subsequent requests
    """
    try:
        old_session_uuid = uuid.UUID(request.old_session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid old_session_id format. Must be a valid UUID."
        )
    
    # Terminate all active objects in old session
    terminated_count = ModelObjectService.terminate_session_objects(
        db=db,
        session_id=old_session_uuid
    )
    
    # Generate new session ID
    new_session_id = str(uuid.uuid4())
    
    return {
        "new_session_id": new_session_id,
        "terminated_count": terminated_count,
        "message": f"New chat session created. {terminated_count} model object(s) terminated."
    }


@router.get("/session/{session_id}", response_model=List[ModelObjectResponse])
async def get_session_objects(
    session_id: str,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """
    Get all model objects for a specific session
    Returns objects ordered by creation time (newest first)
    
    Useful for:
    - Viewing inference history for a session
    - Debugging model selection patterns
    - Analytics and monitoring
    """
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session_id format. Must be a valid UUID."
        )
    
    objects = ModelObjectService.get_session_objects(
        db=db,
        session_id=session_uuid,
        limit=limit
    )
    
    return [obj.to_dict() for obj in objects]


@router.get("/session/{session_id}/active", response_model=ModelObjectResponse)
async def get_active_session_object(
    session_id: str,
    db: Session = Depends(get_db)
):
    """
    Get the currently active (non-terminated) model object for a session
    Returns the most recent active object
    """
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session_id format. Must be a valid UUID."
        )
    
    obj = ModelObjectService.get_active_session_object(
        db=db,
        session_id=session_uuid
    )
    
    if not obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No active model object found for session {session_id}"
        )
    
    return obj.to_dict()


@router.get("/{object_id}", response_model=ModelObjectResponse)
async def get_model_object(
    object_id: str,
    db: Session = Depends(get_db)
):
    """
    Get a specific model object by ID
    """
    try:
        model_uuid = uuid.UUID(object_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid object_id format. Must be a valid UUID."
        )
    
    obj = ModelObjectService.get_model_object(db=db, model_id=model_uuid)
    
    if not obj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model object with id {object_id} not found"
        )
    
    return obj.to_dict()


# ===== Include Router in Main App =====
# 
# In your main FastAPI app (e.g., main.py):
# 
# from fastapi import FastAPI
# from routes import router as model_object_router
# 
# app = FastAPI()
# app.include_router(model_object_router)
#
