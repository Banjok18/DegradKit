"""Versioned scoring coefficients supplied with the current recommendation backend."""
from __future__ import annotations

LEGACY_COEFFICIENTS = {'WP': {'base': 20.0, 'nonmonotone_evidence': 0.65, 'heavy_tail_evidence': 0.15, 'monotone_penalty': -0.35}, 'GP': {'base': 20.0, 'monotone_evidence': 0.55, 'right_skew_evidence': 0.35, 'nonmonotone_penalty': -0.45, 'heavy_tail_penalty': -0.1}, 'IGP': {'base': 15.0, 'monotone_evidence': 0.45, 'right_skew_evidence': 0.25, 'heavy_tail_evidence': 0.35, 'nonmonotone_penalty': -0.35}, 'TEDP': {'base': 25.0, 'monotone_evidence': 0.3, 'right_skew_evidence': 0.25, 'heavy_tail_evidence': 0.25, 'nonmonotone_evidence': 0.15, 'variance_power_flexibility_bonus': 0.18}, 'WHDP': {'base': 10.0, 'mixture_evidence': 0.4, 'heavy_tail_evidence': 0.25, 'right_skew_evidence': 0.2, 'monotone_evidence': 0.1}}
CALIBRATED_PROFILE = {'version': 'seven-case-calibration-20261012', 'training_datasets': ['Stress', 'gaalaser_SMRD', 'alloya_SMRD', 'PC2', 'LED_data', 'Battery_WHDP', 'Transmission_Wear'], 'heldout_datasets': ['LED_25C', 'LED_60C', 'LED_90C'], 'coefficients': {'WP': {'base': 20.0, 'nonmonotone_evidence': 0.23435105, 'heavy_tail_evidence': 0.0, 'monotone_penalty': -0.38778627}, 'GP': {'base': 20.0, 'monotone_evidence': 0.3584763311, 'right_skew_evidence': 0.2260729201, 'nonmonotone_penalty': -0.45, 'heavy_tail_penalty': -0.1788748566}, 'IGP': {'base': 15.0, 'monotone_evidence': 0.294205217, 'right_skew_evidence': 0.1491916122, 'heavy_tail_evidence': 0.2818836246, 'nonmonotone_penalty': -0.35}, 'TEDP': {'base': 25.0, 'monotone_evidence': 0.21736824, 'right_skew_evidence': 0.2187585066, 'heavy_tail_evidence': 0.3296915566, 'nonmonotone_evidence': 0.0, 'variance_power_flexibility_bonus': 0.0734257469}, 'WHDP': {'base': 10.0, 'mixture_evidence': 0.3240309616, 'heavy_tail_evidence': 0.4100105812, 'right_skew_evidence': 0.2786406875, 'monotone_evidence': 0.2936713164}}, 'rule_weight': 0.7, 'required_margin': 3.0, 'scope': 'Seven-case calibration against conditional full-sample converged AICc reference; three related LED cases jointly held out', 'formula': 'clip(base + sum(coefficient * frozen evidence), 0, 100); retain native scope floor and existing online fusion', 'training_method': 'Sign-constrained squared pairwise-margin loss with L2 shrinkage; training-only leave-one-dataset-out regularization selection', 'regularization': 10.0, 'new_provider_calls': 0}

def validated_score_profile(profile):
    import copy
    import math
    if not isinstance(profile, dict) or not profile.get('version'):
        raise ValueError('Score profile must have a version')
    coefficients = profile.get('coefficients', {})
    if set(coefficients) != set(LEGACY_COEFFICIENTS):
        raise ValueError('Score profile must define all five models')
    for model, defaults in LEGACY_COEFFICIENTS.items():
        values = coefficients[model]
        if set(values) != set(defaults):
            raise ValueError('Score profile coefficient keys do not match')
        for key, default in defaults.items():
            value = values[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)):
                raise ValueError('Score coefficients must be finite numbers')
            if key == 'base':
                if value != default:
                    raise ValueError('Score intercepts must remain fixed')
            elif not (-2 <= value <= 0 if default < 0 else 0 <= value <= 2):
                raise ValueError('Score coefficient violates sign or bounds')
    return copy.deepcopy(profile)
