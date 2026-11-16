"""Small serialization and validation helpers shared by recommendation modules."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd


def json_ready(value):
    if isinstance(value, pd.DataFrame):
        return json_ready(value.to_dict("records"))
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported record value: {type(value).__name__}")


def finite_number(value, name, *, low=None, high=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    if low is not None and value < low or high is not None and value > high:
        raise ValueError(f"{name} is outside its allowed range.")
    return value


def text_list(value, name, *, required=False):
    if value is None and not required:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a list of strings.")
    result = list(dict.fromkeys(item.strip() for item in value if item.strip()))
    if required and not result:
        raise ValueError(f"{name} must contain a nonempty explanation.")
    return result


def final_priority(score):
    if score >= 75:
        return "high"
    if score >= 45:
        return "medium"
    if score >= 20:
        return "low"
    return "not_recommended"
