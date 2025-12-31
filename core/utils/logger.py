import logging
import sys
from datetime import datetime
from typing import Optional

# Configure logging format with handler for console output
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ],
    force=True
)

logger = logging.getLogger(__name__)


def get_logger(name: str = __name__) -> logging.Logger:
    """Get a logger instance with the specified name."""
    return logging.getLogger(name)


class InferenceLogger:
    
    @staticmethod
    def session_created(session_id: str):
        logger.info(f"[SESSION] Session ID: {session_id}")
    
    @staticmethod
    def model_object_created(model_id: str):
        logger.info(f"[MODEL OBJECT] Created (ID: {model_id})")
    
    @staticmethod
    def decision_started(prompt: str):
        prompt_preview = prompt[:50] + "..." if len(prompt) > 50 else prompt
        logger.info(f"[DECISION] Analyzing prompt: {prompt_preview}")
    
    @staticmethod
    def decision_completed(model_name: str, display_name: str, reasoning: str):
        logger.info(f"[DECISION] Selected: {display_name} ({model_name})")
        logger.info(f"[DECISION] Reasoning: {reasoning}")
    
    @staticmethod
    def usage_check(model_name: str, current: int, limit: int):
        logger.info(f"[USAGE] {model_name}: {current}/{limit} requests")
    
    @staticmethod
    def usage_limit_exceeded(model_name: str, limit: int):
        logger.warning(f"[USAGE] LIMIT REACHED: {model_name} ({limit}/{limit})")
    
    @staticmethod
    def execution_started(model_name: str):
        logger.info(f"[EXECUTION] Started with {model_name}")
    
    @staticmethod
    def execution_completed(tokens: int, latency: float):
        logger.info(f"[EXECUTION] Completed - {tokens} tokens in {latency:.2f}s")
    
    @staticmethod
    def execution_failed(error: str):
        logger.error(f"[EXECUTION] Failed: {error}")
    
    @staticmethod
    def database_updated(model_id: str, status: str):
        logger.info(f"[DATABASE] Model object {model_id} updated: {status}")
    
    @staticmethod
    def pipeline_completed(total_tokens: int, latency: float):
        logger.info(f"[PIPELINE] Completed - {total_tokens} tokens in {latency:.2f}s")
        logger.info("=" * 60)
    
    @staticmethod
    def error(message: str):
        logger.error(f"[ERROR] {message}")
    
    @staticmethod
    def warning(message: str):
        logger.warning(f"[WARNING] {message}")
    
    @staticmethod
    def info(message: str):
        logger.info(f"[INFO] {message}")
