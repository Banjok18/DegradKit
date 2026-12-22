"""Core algorithms for degradation recommendation, inference, and reliability."""

from .data import DegradationData, prepare_data
from .inference.api import fit_model
from .comparison import compare_models, information_criteria
from .diagnostics import diagnose_fit
from .reliability import assess_reliability
from .results import FitResult, DiagnosticResult, ReliabilityResult
from .recommendation import (
    recommend_models, diagnose_data, RecommendationAgent, DeepSeekClient,
    LLMProviderError, RecommendationConfig, ModelCandidate, RecommendationResult,
)

__version__ = "0.2.2.dev0"
__all__ = [
    "prepare_data",
    "fit_model",
    "compare_models",
    "information_criteria",
    "diagnose_fit",
    "assess_reliability",
    "DegradationData",
    "FitResult",
    "DiagnosticResult",
    "ReliabilityResult",
    "recommend_models",
    "diagnose_data",
    "RecommendationAgent",
    "DeepSeekClient",
    "LLMProviderError",
    "RecommendationConfig",
    "ModelCandidate",
    "RecommendationResult",
]
