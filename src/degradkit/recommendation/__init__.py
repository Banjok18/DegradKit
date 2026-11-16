"""Statistical evidence, independent LLM assessment, and admissible fit candidates."""

from .api import recommend_models
from .agent import RecommendationAgent
from .client import DeepSeekClient, LLMProviderError
from .config import RecommendationConfig
from .diagnosis import diagnose_data
from ..results import ModelCandidate, RecommendationResult

__all__ = [
    "recommend_models", "diagnose_data", "RecommendationAgent", "DeepSeekClient",
    "LLMProviderError", "RecommendationConfig", "ModelCandidate", "RecommendationResult",
]
