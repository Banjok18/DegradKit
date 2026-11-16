"""Confirmed engineering facts and separate hypotheses for the recommendation agent."""

from __future__ import annotations

from copy import deepcopy

from ._utils import finite_number, text_list

FACT_FIELDS = (
    "object_name", "component", "degradation_measure", "failure_direction",
    "operating_environment", "known_mechanism", "failure_threshold", "user_priority",
)
CONTEXT_FIELDS = FACT_FIELDS + ("hypotheses", "unknown_information")


def validate_context(context=None):
    if context is None:
        return {}
    if not isinstance(context, dict) or set(context) - set(CONTEXT_FIELDS):
        raise ValueError("context contains unsupported engineering fields.")
    result = {}
    for key, value in context.items():
        if key in {"hypotheses", "unknown_information"}:
            result[key] = text_list(value, key)
        elif value is None or value == "":
            continue
        elif key == "failure_threshold":
            result[key] = finite_number(value, key)
        elif not isinstance(value, str):
            raise ValueError(f"{key} must be a string.")
        else:
            result[key] = value.strip()
    return result


def merge_context(base, patch, clear_fields=()):
    if not isinstance(clear_fields, (list, tuple)) or any(key not in CONTEXT_FIELDS for key in clear_fields):
        raise ValueError("clear_context_fields contains an unknown field.")
    patch = validate_context(patch)
    result = deepcopy(base)
    for key in clear_fields:
        result.pop(key, None)
    for key, value in patch.items():
        if value not in (None, "", [], {}):
            result[key] = value
    return result
