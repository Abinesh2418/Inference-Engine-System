import uuid
from datetime import datetime
from sqlalchemy import Column, String, Boolean, Float, DateTime, Text, Enum as SQLEnum, Integer, JSON
from sqlalchemy.dialects.postgresql import UUID, JSONB
import enum
from model_object_creation.database import Base


class ModelStatus(str, enum.Enum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    TERMINATED = "TERMINATED"
    FAILED = "FAILED"


class ModelObject(Base):
    __tablename__ = "model_objects"

    # Primary key - custom human-readable format instead of UUID
    id = Column(String(20), primary_key=True)  # YYYYMMDD_HHMMSS_XXXX format
    
    # Session tracking - isolates chat sessions
    session_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    
    # User input and inference details
    user_input = Column(Text, nullable=False)
    task_type = Column(String(100), nullable=True)
    selected_model = Column(String(255), nullable=True)
    
    # Decision Agent tracking (NEW ARCHITECTURE)
    candidate_models = Column(JSONB, nullable=True)  # Initial candidates from similarity search
    eliminated_models = Column(JSONB, nullable=True)  # Models eliminated with reasons
    ranked_models_list = Column(JSONB, nullable=True)  # Final ranked list from Decision Agent
    models_attempted = Column(JSONB, nullable=True)  # Sequential fallback attempts
    decision_weights = Column(JSONB, nullable=True)  # Scoring weights used
    failure_reasons = Column(JSONB, nullable=True)  # Why each model failed during execution
    
    # Status tracking
    status = Column(
        SQLEnum(ModelStatus, name="model_status"),
        default=ModelStatus.CREATED,
        nullable=False,
        index=True
    )
    
    # Performance and fallback tracking
    rate_limit_hit = Column(Boolean, default=False, nullable=False)
    fallback_used = Column(Boolean, default=False, nullable=False)
    recall = Column(Float, nullable=True)  # Model recall/accuracy metric
    latency = Column(Float, nullable=True)  # Response time in seconds
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    terminated_at = Column(DateTime, nullable=True)
    
    def __repr__(self):
        return f"<ModelObject(id={self.id}, session_id={self.session_id}, status={self.status})>"
    
    def to_dict(self):
        return {
            "id": str(self.id),
            "session_id": str(self.session_id),
            "user_input": self.user_input,
            "task_type": self.task_type,
            "selected_model": self.selected_model,
            "candidate_models": self.candidate_models,
            "eliminated_models": self.eliminated_models,
            "ranked_models_list": self.ranked_models_list,
            "models_attempted": self.models_attempted,
            "decision_weights": self.decision_weights,
            "failure_reasons": self.failure_reasons,
            "status": self.status.value if isinstance(self.status, ModelStatus) else self.status,
            "rate_limit_hit": self.rate_limit_hit,
            "fallback_used": self.fallback_used,
            "recall": self.recall,
            "latency": self.latency,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "terminated_at": self.terminated_at.isoformat() if self.terminated_at else None
        }
