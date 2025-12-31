
import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import and_

from model_object_creation.models import ModelObject, ModelStatus
from core.utils.id_generator import generate_model_object_id


class ModelObjectService:
    
    @staticmethod
    def create_model_object(
        db: Session,
        session_id: uuid.UUID,
        user_input: str,
        task_type: Optional[str] = None
    ) -> ModelObject:
        custom_id = generate_model_object_id()
        
        model_obj = ModelObject(
            id=custom_id,  # YYYYMMDD_HHMMSS_XXXX format
            session_id=session_id,
            user_input=user_input,
            task_type=task_type,
            status=ModelStatus.CREATED,
            rate_limit_hit=False,
            fallback_used=False
        )
        
        db.add(model_obj)
        db.commit()
        db.refresh(model_obj)
        
        return model_obj
    
    @staticmethod
    def update_model_object(
        db: Session,
        model_id: str,
        selected_model: Optional[str] = None,
        status: Optional[ModelStatus] = None,
        recall: Optional[float] = None,
        latency: Optional[float] = None,
        rate_limit_hit: Optional[bool] = None,
        fallback_used: Optional[bool] = None,
        task_type: Optional[str] = None,
        decision_agent: Optional[str] = None,
        candidate_models: Optional[List[Dict[str, Any]]] = None,
        eliminated_models: Optional[List[Dict[str, Any]]] = None,
        ranked_models_list: Optional[List[Dict[str, Any]]] = None,
        models_attempted: Optional[List[Dict[str, Any]]] = None,
        decision_weights: Optional[Dict[str, float]] = None,
        failure_reasons: Optional[List[str]] = None
    ) -> Optional[ModelObject]:
        model_obj = db.query(ModelObject).filter(ModelObject.id == model_id).first()
        
        if not model_obj:
            return None
        
        # Update fields if provided
        if selected_model is not None:
            model_obj.selected_model = selected_model
        if status is not None:
            model_obj.status = status
        if recall is not None:
            model_obj.recall = recall
        if latency is not None:
            model_obj.latency = latency
        if rate_limit_hit is not None:
            model_obj.rate_limit_hit = rate_limit_hit
        if fallback_used is not None:
            model_obj.fallback_used = fallback_used
        if task_type is not None:
            model_obj.task_type = task_type
        if decision_agent is not None:
            model_obj.decision_agent = decision_agent
        if candidate_models is not None:
            model_obj.candidate_models = candidate_models
        if eliminated_models is not None:
            model_obj.eliminated_models = eliminated_models
        if ranked_models_list is not None:
            model_obj.ranked_models_list = ranked_models_list
        if models_attempted is not None:
            model_obj.models_attempted = models_attempted
        if decision_weights is not None:
            model_obj.decision_weights = decision_weights
        if failure_reasons is not None:
            model_obj.failure_reasons = failure_reasons
        
        db.commit()
        db.refresh(model_obj)
        
        return model_obj
    
    @staticmethod
    def terminate_model_object(
        db: Session,
        model_id: str
    ) -> Optional[ModelObject]:
        model_obj = db.query(ModelObject).filter(ModelObject.id == model_id).first()
        
        if not model_obj:
            return None
        
        model_obj.status = ModelStatus.TERMINATED
        model_obj.terminated_at = datetime.utcnow()
        
        db.commit()
        db.refresh(model_obj)
        
        return model_obj
    
    @staticmethod
    def terminate_session_objects(
        db: Session,
        session_id: uuid.UUID
    ) -> int:
        active_objects = db.query(ModelObject).filter(
            and_(
                ModelObject.session_id == session_id,
                ModelObject.status.in_([ModelStatus.CREATED, ModelStatus.RUNNING])
            )
        ).all()
        
        count = 0
        for obj in active_objects:
            obj.status = ModelStatus.TERMINATED
            obj.terminated_at = datetime.utcnow()
            count += 1
        
        db.commit()
        return count
    
    @staticmethod
    def get_model_object(
        db: Session,
        model_id: str
    ) -> Optional[ModelObject]:
        return db.query(ModelObject).filter(ModelObject.id == model_id).first()
    
    @staticmethod
    def get_session_objects(
        db: Session,
        session_id: uuid.UUID,
        limit: int = 50
    ) -> List[ModelObject]:
        return db.query(ModelObject).filter(
            ModelObject.session_id == session_id
        ).order_by(
            ModelObject.created_at.desc()
        ).limit(limit).all()
    
    @staticmethod
    def get_active_session_object(
        db: Session,
        session_id: uuid.UUID
    ) -> Optional[ModelObject]:
        return db.query(ModelObject).filter(
            and_(
                ModelObject.session_id == session_id,
                ModelObject.status.in_([ModelStatus.CREATED, ModelStatus.RUNNING])
            )
        ).order_by(
            ModelObject.created_at.desc()
        ).first()
    
    @staticmethod
    def mark_as_failed(
        db: Session,
        model_id: str,
        error_reason: Optional[str] = None
    ) -> Optional[ModelObject]:
        model_obj = db.query(ModelObject).filter(ModelObject.id == model_id).first()
        
        if not model_obj:
            return None
        
        model_obj.status = ModelStatus.FAILED
        # Note: error_reason is not in schema, consider adding if needed
        
        db.commit()
        db.refresh(model_obj)
        
        return model_obj


# Convenience function for typical inference flow
def handle_inference_request(
    db: Session,
    session_id: uuid.UUID,
    user_input: str,
    selected_model: str,
    task_type: str,
    recall: Optional[float] = None,
    latency: Optional[float] = None,
    rate_limit_hit: bool = False,
    fallback_used: bool = False
) -> ModelObject:
    model_obj = ModelObjectService.create_model_object(
        db=db,
        session_id=session_id,
        user_input=user_input,
        task_type=task_type
    )
    
    # Update with inference results and mark as running
    model_obj = ModelObjectService.update_model_object(
        db=db,
        model_id=model_obj.id,
        selected_model=selected_model,
        status=ModelStatus.RUNNING,
        rate_limit_hit=rate_limit_hit,
        fallback_used=fallback_used
    )
    
    # Mark as terminated with final metrics
    model_obj = ModelObjectService.update_model_object(
        db=db,
        model_id=model_obj.id,
        status=ModelStatus.TERMINATED,
        recall=recall,
        latency=latency
    )
    
    # Set terminated timestamp
    model_obj = ModelObjectService.terminate_model_object(
        db=db,
        model_id=model_obj.id
    )
    
    return model_obj
