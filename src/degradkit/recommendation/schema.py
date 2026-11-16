"""Validation of all five independent model scores and admissible configurations."""

from __future__ import annotations

from copy import deepcopy
import re
from urllib.parse import urlsplit

from ._utils import final_priority, finite_number, json_ready, text_list
from .config import CASES, DISTRIBUTIONS, MODELS, TIME_FORMS


def _english_text(value, name):
    if isinstance(value, dict):
        value = value.get("en_US", "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    return value.strip()


def _research_record(value):
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("status") not in {"succeeded", "no_results"}:
        raise ValueError("Invalid literature lookup record.")
    sources = value.get("sources", [])
    if not isinstance(sources, list):
        raise ValueError("Literature sources must be a list.")
    result, seen = [], set()
    for item in sources:
        if not isinstance(item, dict):
            raise ValueError("Invalid literature source.")
        source_id, url = item.get("id"), item.get("url")
        if not isinstance(source_id, str) or not re.fullmatch(r"S[1-9][0-9]*", source_id) or source_id in seen:
            raise ValueError("Literature source identifiers must be unique S1-style labels.")
        if not isinstance(url, str) or urlsplit(url).scheme not in {"http", "https"} or not urlsplit(url).netloc:
            raise ValueError("Literature source URLs must use HTTP(S).")
        seen.add(source_id)
        source = {"id": source_id, "url": url}
        for key in ["title", "abstract", "publisher", "evidence_scope"]:
            source[key] = _english_text(item.get(key), key)
        result.append(source)
    if value["status"] == "no_results" and result:
        raise ValueError("A no-results lookup cannot contain literature sources.")
    return {"query": _english_text(value.get("query"), "query"), "status": value["status"], "sources": result}


def validate_llm_response(response: dict, diagnosis: dict, config) -> dict:
    """Validate raw provider scores and apply each support-conflict penalty once."""
    if not isinstance(response, dict):
        raise ValueError("The LLM recommendation must be a JSON object.")
    if response.get("score_stage") == "validated_penalized":
        raise ValueError("Provide raw provider scores; these scores have already been adjusted.")
    rows = response.get("baseline_model_recommendation")
    if not isinstance(rows, list) or len(rows) != len(MODELS) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("The LLM must score all five process families exactly once.")
    names = [row.get("model") for row in rows]
    if any(not isinstance(name, str) for name in names):
        raise ValueError("Each model name must be a string.")
    names = [name.upper() for name in names]
    if len(set(names)) != len(MODELS) or set(names) != set(MODELS):
        raise ValueError("The LLM must score all five process families exactly once.")
    negative_ratio = diagnosis["feature_summary"]["negative_increment_ratio"]
    clean_rows = []
    for model, row in zip(names, rows):
        raw_score = finite_number(row.get("score"), "model score", low=0, high=100)
        reasons = (row.get("reasons_localized") or {}).get("en_US") if isinstance(row.get("reasons_localized"), dict) else None
        reasons = text_list(row.get("reasons") if reasons is None else reasons, "reasons", required=True)
        penalty = config.conflict_penalty if negative_ratio >= config.negative_increment_threshold and model in {"GP", "IGP"} else 0.0
        score = max(0.0, raw_score - penalty)
        clean_rows.append({
            "model": model, "score": score, "raw_score": raw_score,
            "penalty": penalty, "priority": final_priority(score), "reasons": reasons,
            "constraint_notes": ["The negative-increment ratio activates the monotone-process conflict penalty."] if penalty else [],
        })
    notes = []
    cases = text_list(response.get("recommended_estimation_cases", []), "recommended_estimation_cases")
    if set(cases) - set(CASES):
        notes.append("Unsupported estimation cases were excluded.")
    cases = [item for item in cases if item in CASES]
    time_block = response.get("time_form_recommendation", {})
    if not isinstance(time_block, dict):
        raise ValueError("time_form_recommendation must be an object.")
    forms = text_list(time_block.get("recommended_time_forms", []), "recommended_time_forms")
    if set(forms) - set(TIME_FORMS):
        notes.append("Unsupported time forms were excluded.")
    forms = [item for item in forms if item in TIME_FORMS]
    re_block = response.get("random_effect_recommendation", {})
    if not isinstance(re_block, dict):
        raise ValueError("random_effect_recommendation must be an object.")
    random_effects = {}
    for effect in ["eta", "lambda"]:
        block = re_block.get(effect, {})
        if not isinstance(block, dict):
            raise ValueError("Each random-effect recommendation must be an object.")
        dist = block.get("default_distribution", block.get("default_dist"))
        if dist is not None:
            if dist not in DISTRIBUTIONS:
                notes.append(f"Unsupported {effect} distribution was excluded.")
            else:
                random_effects[effect] = {"default_distribution": dist}
    research = _research_record(response.get("_research"))
    summary = _english_text(response.get("integrated_recommendation_summary", response.get("summary", "")), "summary")
    physical_basis = _english_text(response.get("physical_basis"), "physical_basis")
    known_ids = {source["id"] for source in research["sources"]} if research else set()
    cited = set(re.findall(r"\[(S[1-9][0-9]*)\]", " ".join([summary, physical_basis] + [reason for row in clean_rows for reason in row["reasons"]])))
    if cited - known_ids:
        raise ValueError("A cited literature identifier was not returned by the lookup.")
    provider = response.get("_provider", {})
    if not isinstance(provider, dict):
        raise ValueError("Invalid provider metadata.")
    usage = provider.get("usage") or {}
    if not isinstance(usage, dict):
        raise ValueError("Invalid provider usage metadata.")
    safe_provider = {key: _english_text(provider.get(key), key) for key in ["name", "model", "finish_reason"]}
    safe_provider["usage"] = {key: finite_number(value, key, low=0) for key, value in usage.items() if key in {"prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"}}
    return json_ready({
        "score_stage": "validated_penalized",
        "baseline_model_recommendation": clean_rows,
        "recommended_estimation_cases": cases,
        "time_form_recommendation": {"recommended_time_forms": forms},
        "random_effect_recommendation": random_effects,
        "integrated_recommendation_summary": summary, "physical_basis": physical_basis,
        "uncertainty": text_list(response.get("uncertainty", []), "uncertainty"),
        "warnings": text_list(response.get("warnings", []), "warnings"),
        "validation_notes": notes, "_provider": safe_provider, "_research": deepcopy(research),
    })
