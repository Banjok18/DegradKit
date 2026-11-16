"""Results shared by inference, comparison, diagnostics, and reliability."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class FitResult:
    estimates: dict
    data_signature: str
    n_units: int
    settings: dict
    history: pd.DataFrame = field(default_factory=pd.DataFrame)
    candidates: pd.DataFrame = field(default_factory=pd.DataFrame)
    metadata: dict = field(default_factory=dict)

    @property
    def model(self) -> str:
        return self.estimates["model"]

    @property
    def time_form(self) -> str:
        return self.estimates["time_form"]

    @property
    def random_effect(self) -> str:
        return self.estimates["random_effect_location"]

    @property
    def converged(self) -> bool:
        return bool(self.estimates["converged"])

    @property
    def loglik(self) -> float:
        return float(self.estimates["loglik"])

    @property
    def parameters(self) -> dict:
        keys = ["eta", "lambda", "rho", "d", "cv_eta", "cv_lambda"]
        keys += [
            f"{prefix}_{family}"
            for family in ["WP", "GP", "IGP"]
            for prefix in ["delta", "eta", "lambda"]
        ]
        return {key: self.estimates[key] for key in keys if key in self.estimates}

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([self.estimates])


@dataclass
class DiagnosticResult:
    values: pd.DataFrame
    metrics: dict
    metadata: dict


@dataclass
class ReliabilityResult:
    curves: pd.DataFrame
    quantiles: pd.Series
    restricted_mean: float
    method: str
    metadata: dict


@dataclass(frozen=True)
class ModelCandidate:
    model: str
    time_form: str = "linear"
    random_effect: str = "none"
    eta_dist: str | None = None
    lambda_dist: str | None = None

    def to_fit_kwargs(self) -> dict:
        result = {
            "model": self.model,
            "time_form": self.time_form,
            "random_effect": self.random_effect,
        }
        if self.eta_dist is not None:
            result["eta_dist"] = self.eta_dist
        if self.lambda_dist is not None:
            result["lambda_dist"] = self.lambda_dist
        return result


@dataclass
class RecommendationResult:
    ranking: pd.DataFrame
    candidates: list[ModelCandidate]
    data_signature: str
    diagnosis: dict
    rule_recommendation: dict
    llm_recommendation: dict | None
    context: dict
    metadata: dict

    def summary(self) -> pd.DataFrame:
        return self.ranking.copy(deep=True)

    def raw_llm_response(self) -> dict | None:
        """Restore raw scores for reproducible replay without a second penalty."""
        from copy import deepcopy
        from .recommendation._utils import final_priority

        if self.llm_recommendation is None:
            return None
        result = deepcopy(self.llm_recommendation)
        result.pop("score_stage", None)
        for row in result["baseline_model_recommendation"]:
            row["score"] = row.pop("raw_score")
            row["priority"] = final_priority(row["score"])
            row.pop("penalty", None)
            row.pop("constraint_notes", None)
        result["_data_signature"] = self.data_signature
        return result

    def to_dict(self) -> dict:
        from .recommendation._utils import json_ready

        return json_ready({
            "schema_version": "degradkit-recommendation-v1",
            "data_signature": self.data_signature,
            "ranking": self.ranking,
            "candidates": [item.to_fit_kwargs() for item in self.candidates],
            "diagnosis": self.diagnosis,
            "rule_recommendation": self.rule_recommendation,
            "llm_recommendation": self.llm_recommendation,
            "raw_llm_response": self.raw_llm_response(),
            "context": self.context,
            "metadata": self.metadata,
        })

    def save(self, path) -> None:
        import json
        from pathlib import Path

        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
