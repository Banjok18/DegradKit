"""Per-call settings for the supplied rule and LLM recommendation algorithms."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal

from ._utils import finite_number
from .profiles import CALIBRATED_PROFILE, validated_score_profile

MODELS = ("WP", "GP", "IGP", "TEDP", "WHDP")
TIME_FORMS = ("linear", "power", "exp")
CASES = (
    "linear_fixed", "linear_RE_eta", "linear_RE_lambda", "linear_RE_both",
    "nonlinear_fixed", "nonlinear_RE_eta", "nonlinear_RE_lambda", "nonlinear_RE_both",
)
DISTRIBUTIONS = ("normal", "lognormal", "gamma", "inverse_gaussian")
PRIOR_FIELDS = (
    "possible_recovery_or_rebound", "possible_measurement_noise",
    "possible_mixture_mechanism", "unit_to_unit_rate_heterogeneity",
    "unit_to_unit_volatility_heterogeneity",
)


@dataclass
class RecommendationConfig:
    rule_weight: float = 0.70
    candidate_threshold: float = 20.0
    negative_increment_threshold: float = 0.20
    conflict_penalty: float = 30.0
    candidate_model_scope: str = "auto"
    candidate_random_effect_scope: str = "auto"
    mechanism_priors: dict = field(default_factory=dict)
    score_profile: dict | None = None

    @property
    def llm_weight(self):
        return float(Decimal("1") - Decimal(str(self.rule_weight)))

    def validated(self):
        config = deepcopy(self)
        for name, high in [("rule_weight", 1), ("candidate_threshold", 100),
                           ("negative_increment_threshold", 1), ("conflict_penalty", 100)]:
            setattr(config, name, finite_number(getattr(config, name), name, low=0, high=high))
        if config.candidate_model_scope not in {"auto", "all", "monotone_only", "nonmonotone_only"}:
            raise ValueError("Unsupported candidate_model_scope.")
        if config.candidate_random_effect_scope not in {"auto", "none", "eta_only", "lambda_only", "both", "all"}:
            raise ValueError("Unsupported candidate_random_effect_scope.")
        if not isinstance(config.mechanism_priors, dict):
            raise ValueError("mechanism_priors must be a dictionary of confirmed priors.")
        allowed = set(PRIOR_FIELDS) | {"theoretical_monotonicity"}
        if set(config.mechanism_priors) - allowed:
            raise ValueError("Unknown mechanism prior.")
        for name in PRIOR_FIELDS:
            if config.mechanism_priors.get(name, "unknown") not in {"yes", "no", "unknown"}:
                raise ValueError(f"{name} must be yes, no, or unknown.")
        if config.mechanism_priors.get("theoretical_monotonicity", "unknown") not in {
            "unknown", "monotone_accumulative", "nonmonotone_fluctuating"
        }:
            raise ValueError("Unsupported theoretical_monotonicity.")
        profile = CALIBRATED_PROFILE if config.score_profile is None else config.score_profile
        config.score_profile = validated_score_profile(profile)
        return config

    def rule_input(self):
        return {
            "mechanism_priors": deepcopy(self.mechanism_priors),
            "modeling_preferences": {
                "score_profile": deepcopy(self.score_profile),
                "candidate_model_scope": self.candidate_model_scope,
                "candidate_random_effect_scope": self.candidate_random_effect_scope,
            },
        }
