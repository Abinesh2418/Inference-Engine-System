from typing import Dict, Any
import time
import uuid
from datetime import datetime
import numpy as np

from core.clients.groq_client import get_groq_client
from core.tracking.usage_tracker import get_usage_tracker
from core.utils.logger import InferenceLogger
from core.performance_tracker import get_performance_tracker
from core.tfidf_embeddings import get_tfidf_embeddings
from fallback.fallback_handler import get_fallback_handler
from embeddings import get_similarity_search
from decision_agent import get_decision_agent

from model_object_creation.database import SessionLocal
from model_object_creation.model_object_service import ModelObjectService
from model_object_creation.models import ModelStatus


class InferenceService:
    """
    Main inference orchestration following the embedding + Decision Agent architecture.
    
    Flow:
    1. User Request → Session & Model Object Creation
    2. Prompt Embedding Generation
    3. Similarity Search → Top-K Candidate Models
    4. Decision Agent → Elimination → Scoring → Ranked List
    5. Fallback Execution Trajectory
    6. Response Formatting
    """
    
    def __init__(self, daily_limit: int = 100):
        self.groq_client = get_groq_client()
        self.tracker = get_usage_tracker(daily_limit=daily_limit)
        self.fallback_handler = get_fallback_handler(daily_limit=daily_limit)
        self.similarity_search = get_similarity_search()
        self.decision_agent = get_decision_agent(usage_tracker=self.tracker)
        self.performance_tracker = get_performance_tracker()
        self.tfidf_embeddings = get_tfidf_embeddings()
    
    def estimate_prompt_length(self, prompt: str) -> int:
        """
        Estimate prompt length in tokens (rough approximation).
        
        Args:
            prompt: User input text
            
        Returns:
            Estimated token count
        """
        # Rough estimate: ~1.3 tokens per word for English text
        word_count = len(prompt.split())
        return int(word_count * 1.3)
    
    def _infer_task_type(self, prompt: str) -> str:
        """
        Infer task type from prompt using embedding-based dynamic detection.
        
        Uses the same 16-dimensional embedding logic from similarity search
        to determine task type. Fully dynamic - no hardcoded keywords!
        
        Args:
            prompt: User's input prompt
            
        Returns:
            Task type string (coding, math, chat, etc.)
        """
        # Generate embedding using existing similarity search logic
        embedding = self.similarity_search.generate_prompt_embedding(prompt)
        
        # Map dimensions to task types (order matches embedding dimensions)
        dimension_to_task = [
            "coding",              # 0
            "reasoning",           # 1
            "math",                # 2
            "chat",                # 3
            "creative",            # 4
            "multilingual",        # 5
            "general_purpose",     # 6 (speed dimension)
            "general_purpose",     # 7 (quality dimension)
            "general_purpose",     # 8 (context_size dimension)
            "general_purpose",     # 9 (reliability dimension)
            "general_purpose",     # 10 (cost_efficiency dimension)
            "general_purpose",     # 11 (general_purpose)
            "technical_writing",   # 12
            "summarization",       # 13
            "qa",                  # 14
            "general_purpose"      # 15 (instruction_following)
        ]
        
        # Find the dimension with highest score
        max_idx = int(np.argmax(embedding))
        detected_task = dimension_to_task[max_idx]
        
        # If the max score is very low, default to general_purpose
        if embedding[max_idx] < 0.1:
            detected_task = "general_purpose"
        
        InferenceLogger.info(f"[TASK DETECTION] Detected task type: {detected_task} (dimension {max_idx}, score: {embedding[max_idx]:.3f})")
        
        return detected_task
    
    def execute_inference(
        self,
        prompt: str,
        user_id: str,
        session_id: str = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        top_k_candidates: int = 10,
        decision_constraints: Dict = None
    ) -> Dict[str, Any]:
        """
        Main inference method following the complete architecture.
        
        Args:
            prompt: User's input prompt
            user_id: User identifier
            session_id: Optional session UUID
            max_tokens: Maximum tokens in response
            temperature: LLM temperature
            top_k_candidates: Number of candidates from similarity search
            decision_constraints: Optional constraints for Decision Agent
            
        Returns:
            Response dictionary with model output and trajectory
        """
        start_time = time.time()
        timestamp = datetime.utcnow().isoformat()
        
        # Generate session_id if not provided
        if session_id is None:
            session_id = str(uuid.uuid4())
            InferenceLogger.session_created(session_id)
        
        # Convert session_id to UUID
        try:
            session_uuid = uuid.UUID(session_id)
        except ValueError:
            session_uuid = uuid.uuid4()
        
        # === STEP 1: SESSION & MODEL OBJECT CREATION ===
        db = SessionLocal()
        model_obj = None
        try:
            model_obj = ModelObjectService.create_model_object(
                db=db,
                session_id=session_uuid,
                user_input=prompt
            )
            db.commit()
            InferenceLogger.model_object_created(model_obj.id)
        except Exception as e:
            db.rollback()
            InferenceLogger.error(f"Failed to create model object: {str(e)}")
        
        # === STEP 2: PROMPT EMBEDDING GENERATION ===
        InferenceLogger.info("[EMBEDDINGS] Generating prompt embedding...")
        prompt_embedding = self.similarity_search.generate_prompt_embedding(prompt)
        
        # === STEP 3: SIMILARITY SEARCH → TOP-K CANDIDATES ===
        InferenceLogger.info(f"[SIMILARITY SEARCH] Finding top {top_k_candidates} candidates...")
        candidates = self.similarity_search.find_top_k_candidates(
            prompt=prompt,
            k=top_k_candidates,
            min_similarity=0.0  # Allow all models through this stage
        )
        
        InferenceLogger.info(
            f"[SIMILARITY SEARCH] Found {len(candidates)} candidates - "
            f"Top: {candidates[0]['model_id']} (similarity: {candidates[0]['similarity_score']:.3f})"
        )
        
        # Print all Top-K candidates
        InferenceLogger.info(f"[TOP-K CANDIDATES] All {len(candidates)} candidates:")
        for i, candidate in enumerate(candidates, 1):
            InferenceLogger.info(
                f"  {i}. {candidate['model_id']} - Similarity: {candidate['similarity_score']:.3f}"
            )
        
        # Store candidates in model object
        if model_obj:
            try:
                candidate_list = [
                    {"model_id": c["model_id"], "similarity_score": c["similarity_score"]}
                    for c in candidates
                ]
                ModelObjectService.update_model_object(
                    db=db,
                    model_id=model_obj.id,
                    candidate_models=candidate_list
                )
                db.commit()
            except Exception as e:
                db.rollback()
                InferenceLogger.error(f"Failed to store candidates: {str(e)}")
        
        # === STEP 4: DECISION AGENT → ELIMINATION → SCORING ===
        InferenceLogger.info("[DECISION AGENT] Applying elimination filters and scoring...")
        
        prompt_length = self.estimate_prompt_length(prompt)
        
        if decision_constraints is None:
            decision_constraints = {}
        
        decision_result = self.decision_agent.decide(
            candidates=candidates,
            prompt_length=prompt_length,
            constraints=decision_constraints
        )
        
        ranked_models = decision_result["ranked_models"]
        eliminated_models = decision_result["eliminated_models"]
        filter_stats = decision_result["filter_stats"]
        decision_metadata = decision_result["decision_metadata"]
        
        InferenceLogger.info(
            f"[DECISION AGENT] Ranked {len(ranked_models)} models - "
            f"Eliminated {len(eliminated_models)} models"
        )
        
        if ranked_models:
            InferenceLogger.info(
                f"[DECISION AGENT] Top model: {ranked_models[0]['model_id']} "
                f"(score: {ranked_models[0]['performance_score']:.3f})"
            )
        
        # Store decision results in model object
        if model_obj:
            try:
                ranked_list = [
                    {"model_id": m["model_id"], "performance_score": m["performance_score"]}
                    for m in ranked_models
                ]
                ModelObjectService.update_model_object(
                    db=db,
                    model_id=model_obj.id,
                    decision_agent="decision_agent",  # Always this value
                    eliminated_models=eliminated_models,
                    ranked_models_list=ranked_list,
                    decision_weights=decision_metadata.get("scoring_weights", {})
                )
                db.commit()
            except Exception as e:
                db.rollback()
                InferenceLogger.error(f"Failed to store decision results: {str(e)}")
        
        # Check if any models remain
        if not ranked_models:
            error_msg = "All models were eliminated by Decision Agent filters"
            InferenceLogger.error(f"[DECISION AGENT] {error_msg}")
            
            if model_obj:
                try:
                    ModelObjectService.update_model_object(
                        db=db,
                        model_id=model_obj.id,
                        status=ModelStatus.FAILED
                    )
                    db.commit()
                except Exception as e:
                    db.rollback()
            
            db.close()
            
            return {
                "error": error_msg,
                "session_id": str(session_uuid),
                "candidates": len(candidates),
                "eliminated": eliminated_models,
                "filter_stats": filter_stats
            }
        
        # === STEP 5: FALLBACK EXECUTION TRAJECTORY ===
        InferenceLogger.info("[FALLBACK] Starting sequential model execution...")
        
        fallback_result = self.fallback_handler.execute_with_fallback(
            ranked_models=ranked_models,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        # Calculate total latency
        total_latency = time.time() - start_time
        
        # === STEP 6: RESPONSE FORMATTING ===
        if fallback_result["success"]:
            successful_model = fallback_result["model_id"]
            display_name = fallback_result["display_name"]
            fallback_used = fallback_result["fallback_used"]
            models_attempted = fallback_result.get("attempts", [])
            
            InferenceLogger.info(
                f"[SUCCESS] Model {successful_model} succeeded "
                f"(fallback: {fallback_used}, latency: {total_latency:.2f}s)"
            )
            
            # Record performance for learning
            task_type = self._infer_task_type(prompt)
            self.performance_tracker.record_request(
                model_id=successful_model,
                task_type=task_type,
                success=True,
                latency=total_latency * 1000,  # Convert to ms
                prompt_length=self.estimate_prompt_length(prompt)
            )
            
            # Record prompt for TF-IDF learning
            self.tfidf_embeddings.record_prompt(prompt, task_type)
            
            if model_obj:
                try:
                    ModelObjectService.update_model_object(
                        db=db,
                        model_id=model_obj.id,
                        selected_model=successful_model,
                        models_attempted=models_attempted,
                        status=ModelStatus.TERMINATED,
                        latency=total_latency,
                        fallback_used=fallback_used
                    )
                    ModelObjectService.terminate_model_object(db, model_obj.id)
                    db.commit()
                except Exception as e:
                    db.rollback()
            
            db.close()
            
            return {
                "success": True,
                "selected_model": successful_model,
                "model_display_name": display_name,
                "response": fallback_result["response"],
                "usage": fallback_result["usage"],
                "session_id": str(session_uuid),
                "latency": round(total_latency, 2),
                "fallback_used": fallback_used,
                "trajectory": {
                    "candidates": len(candidates),
                    "eliminated": len(eliminated_models),
                    "ranked": len(ranked_models),
                    "attempted": len(models_attempted),
                    "filter_stats": filter_stats
                }
            }
        else:
            # All models failed
            failure_type = fallback_result.get("failure_type", "unknown")
            attempted_models = fallback_result.get("attempted_models", [])
            
            InferenceLogger.error(
                f"[FAILURE] All models failed "
                f"(type: {failure_type})"
            )
            
            # Record failures for all attempted models
            task_type = self._infer_task_type(prompt)
            for attempt in attempted_models:
                if "model_id" in attempt:
                    self.performance_tracker.record_request(
                        model_id=attempt["model_id"],
                        task_type=task_type,
                        success=False,
                        latency=attempt.get("latency", 0),
                        error_type=attempt.get("error", "unknown"),
                        prompt_length=self.estimate_prompt_length(prompt)
                    )
            
            # Still record prompt for learning
            self.tfidf_embeddings.record_prompt(prompt, task_type)
            
            if model_obj:
                try:
                    ModelObjectService.update_model_object(
                        db=db,
                        model_id=model_obj.id,
                        status=ModelStatus.FAILED,
                        models_attempted=attempted_models,
                        latency=total_latency
                    )
                    db.commit()
                except Exception as e:
                    db.rollback()
            
            db.close()
            
            return {
                "success": False,
                "error": fallback_result["error"],
                "failure_type": failure_type,
                "session_id": str(session_uuid),
                "trajectory": {
                    "candidates": len(candidates),
                    "eliminated": len(eliminated_models),
                    "ranked": len(ranked_models),
                    "attempted": len(attempted_models),
                    "filter_stats": filter_stats
                },
                "attempted_models": attempted_models
            }


# Global inference service instance
_inference_service = None


def get_inference_service(daily_limit: int = 100) -> InferenceService:
    """Get the global inference service instance."""
    global _inference_service
    if _inference_service is None:
        _inference_service = InferenceService(daily_limit=daily_limit)
    return _inference_service
