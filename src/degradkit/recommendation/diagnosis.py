"""Diagnostic evidence computed from the same prepared observations used in fitting."""

from __future__ import annotations

from ..data import DegradationData
from ._diagnosis_engine import DataDiagnoser


def diagnose_data(data: DegradationData) -> dict:
    """Return unit summaries, increment features, and preliminary time-trend fits."""
    if not isinstance(data, DegradationData):
        raise TypeError("data must be returned by prepare_data.")
    data.check_integrity()
    intervals = data.increments[["unit", "time", "increment", "dt"]]
    frame = data.observations.merge(intervals, on=["unit", "time"], how="left", validate="one_to_one", sort=False)
    frame["is_initial"] = frame["time"] == 0
    engine = DataDiagnoser()
    units = engine.compute_unit_summary(frame)
    features = engine.compute_panel_features(frame, units, {})
    return {
        "feature_summary": features,
        "nonlinear_time_precheck": engine.nonlinear_precheck(frame),
        "unit_summary": units,
        "data_signature": data.signature,
        "increment_policy": "all prepared intervals, including a known time-zero baseline interval",
    }


def compact_diagnosis(diagnosis: dict) -> dict:
    """Build provider input without raw trajectories, identifiers, or fitted results."""
    features = diagnosis["feature_summary"]
    keys = (
        "negative_increment_ratio", "zero_increment_ratio", "positive_increment_ratio",
        "negative_magnitude_ratio", "monotone_unit_ratio", "increment_mean", "increment_std",
        "increment_skewness", "increment_kurtosis_excess", "increment_outlier_ratio_iqr",
        "unit_slope_cv", "unit_increment_mean_cv", "unit_increment_std_cv",
        "n_units", "n_increments_total", "n_observations_total", "time_increment_mean", "time_increment_std",
    )
    return {
        "feature_summary": {key: features.get(key) for key in keys},
        "nonlinear_time_precheck": diagnosis["nonlinear_time_precheck"],
    }
