"""
Model Registration Module

Provides API-based dynamic model registration that integrates
with the inference system's embedding store, Decision Agent,
and fallback execution.
"""

from model_registration.model_registry import ModelRegistry, get_model_registry
from model_registration.model_service import ModelService

__all__ = [
    "ModelRegistry",
    "get_model_registry",
    "ModelService"
]
