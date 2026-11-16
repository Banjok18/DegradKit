"""The complete data-to-candidate workflow, with optional online and replay modes."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from ..results import RecommendationResult
from ._rule_engine import RuleEngine
from ._utils import final_priority, json_ready
from .candidates import build_candidates
from .client import DeepSeekClient, LLMProviderError
from .config import CASES, MODELS, RecommendationConfig
from .context import validate_context
from .diagnosis import compact_diagnosis, diagnose_data
from .prompts import MODEL_DEFINITIONS
from .schema import validate_llm_response


def recommendation_payload(diagnosis, context):
    return json_ready({
        "output_language": "en_US", "scoring_protocol": "independent-evidence-v2",
        "object_context": context, "data_diagnosis": compact_diagnosis(diagnosis),
        "model_definitions": MODEL_DEFINITIONS,
        "supported_models": list(MODELS), "supported_cases": list(CASES),
    })


def recommend_models(data, context=None, *, mode="rules", client=None,
                     llm_response=None, fallback=False, config=None):
    """Recommend admissible configurations without estimating model parameters.

    rules performs no network requests. online uses the supplied client or
    DeepSeekClient.from_env(). replay validates raw previously saved LLM scores.
    Online errors raise unless fallback=True explicitly requests rule-only output.
    """
    if mode not in {"rules", "online", "replay"}:
        raise ValueError("mode must be rules, online, or replay.")
    if not isinstance(fallback, bool):
        raise ValueError("fallback must be a boolean.")
    if mode == "replay" and llm_response is None or mode != "replay" and llm_response is not None:
        raise ValueError("Provide llm_response exactly when mode is replay.")
    if mode != "online" and client is not None:
        raise ValueError("A client is used only in online mode.")
    if config is None:
        config = RecommendationConfig()
    if not isinstance(config, RecommendationConfig):
        raise TypeError("config must be RecommendationConfig.")
    config = config.validated()
    context = validate_context(context)
    diagnosis = diagnose_data(data)
    if mode == "replay" and isinstance(llm_response, dict) and llm_response.get("_data_signature", data.signature) != data.signature:
        raise ValueError("The saved LLM response belongs to a different prepared dataset.")
    rule = RuleEngine().build_rule_recommendation(config.rule_input(), diagnosis)
    online, fallback_reason = None, ""
    if mode != "rules":
        try:
            raw = llm_response if mode == "replay" else (client or DeepSeekClient.from_env()).recommend(recommendation_payload(diagnosis, context))
            online = validate_llm_response(raw, diagnosis, config)
        except (LLMProviderError, ValueError):
            if not fallback or mode != "online":
                raise
            fallback_reason = "The online request or response validation failed; explicit rule-only fallback was used."
    rule_rows = {row["model"]: row for row in rule["baseline_model_recommendation"]}
    llm_rows = {row["model"]: row for row in online["baseline_model_recommendation"]} if online else {}
    positive_support = bool((data.increments["increment"] > 0).all())
    rows = []
    for model in MODELS:
        rule_row = rule_rows[model]
        llm_row = llm_rows.get(model)
        rule_score = rule_row["score"]
        score = config.rule_weight * rule_score + config.llm_weight * llm_row["score"] if llm_row else rule_score
        admissible = model not in {"GP", "IGP", "TEDP"} or positive_support
        reasons = list(dict.fromkeys(rule_row["reasons"] + (llm_row["reasons"] if llm_row else [])))
        notes = list(llm_row["constraint_notes"]) if llm_row else []
        if not admissible:
            notes.append("This implementation requires strictly positive increments; no observations were removed.")
        rows.append({
            "model": model, "score": round(score, 3), "unrounded_score": score,
            "rule_score": rule_score, "llm_score": llm_row["score"] if llm_row else None,
            "llm_raw_score": llm_row["raw_score"] if llm_row else None,
            "conflict_penalty": llm_row["penalty"] if llm_row else 0.0,
            "priority": final_priority(score), "admissible": admissible,
            "included": score >= config.candidate_threshold and admissible,
            "reasons": reasons, "constraint_notes": notes,
            "score_components": rule_row["score_components"],
        })
    ranking = pd.DataFrame(rows).sort_values("unrounded_score", ascending=False, kind="stable").reset_index(drop=True)
    candidates, plan = build_candidates(data, ranking, rule, online, config)
    metadata = {
        "scope": "pre_estimation_candidate", "mode": mode,
        "decision_source": "rules_and_llm" if online else "rule_fallback" if fallback_reason else "rules",
        "llm_used": online is not None, "fallback_reason": fallback_reason,
        "scoring_protocol": "independent-evidence-v2", "configuration": asdict(config),
        "fusion_weights": {"rule": config.rule_weight, "llm": config.llm_weight},
        "coefficient_version": config.score_profile["version"],
        "candidate_plan": plan,
        "validation_plan": ["parameter_estimation", "information_criteria", "distributional_diagnostics", "reliability_assessment"],
    }
    return RecommendationResult(ranking, candidates, data.signature, diagnosis, rule, online, context, metadata)
