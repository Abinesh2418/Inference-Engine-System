from pydantic import BaseModel, Field, validator
from typing import Optional


class InferenceRequest(BaseModel):
    user_id: str = Field(
        ...,
        description="Unique identifier for the user making the request",
        min_length=1,
        max_length=255
    )
    
    prompt: str = Field(
        ...,
        description="User's input prompt for the LLM",
        min_length=1,
        max_length=100000  # Increased to support long documents (up to ~100K characters)
    )
    
    session_id: Optional[str] = Field(
        None,
        description="Optional session UUID for tracking chat sessions"
    )
    
    @validator('user_id')
    def validate_user_id(cls, v):
        if not v or not v.strip():
            raise ValueError('user_id cannot be empty')
        return v.strip()
    
    @validator('prompt')
    def validate_prompt(cls, v):
        if not v or not v.strip():
            raise ValueError('prompt cannot be empty')
        return v.strip()
    
    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "123",
                "prompt": "Write Python code to reverse a list"
            }
        }


class InferenceResponse(BaseModel):
    task: str = Field(
        ...,
        description="Detected task category from the prompt"
    )
    
    selected_model: str = Field(
        ...,
        description="Name of the selected model for the task"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "task": "code",
                "selected_model": "gpt-4o"
            }
        }


class ErrorResponse(BaseModel):
    error: str = Field(
        ...,
        description="Error message describing why the request failed"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "No model available for the task: unknown_task"
            }
        }


class HealthResponse(BaseModel):
    status: str
    service: str
    feature: str


class ModelsListResponse(BaseModel):
    """
    Schema for listing all available models
    """
    models: dict
