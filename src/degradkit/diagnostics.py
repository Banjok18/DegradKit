"""Numerical probability-integral-transform diagnostics without plotting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, kstest

from .data import DegradationData
from .models.distributions import increment_cdf, operational_time, population_nodes
from .results import DiagnosticResult, FitResult


def diagnose_fit(
    data: DegradationData,
    result: FitResult,
    *,
    pit_clip: float = 1e-10,
    cdf_grid_size: int = 4096,
) -> DiagnosticResult:
    """Compute prior-predictive PIT values, discrepancies, and descriptive KS statistics."""
    data.check_integrity()
    if data.signature != result.data_signature:
        raise ValueError("Diagnostics must use the same data as the fitted model.")
    if not 0 < pit_clip < 0.5:
        raise ValueError("pit_clip must lie in (0, 0.5).")
    frame = data.increments
    row = result.estimates
    delta = operational_time(frame["time"], form=result.time_form, d=row["d"])
    delta -= operational_time(frame["previous_time"], form=result.time_form, d=row["d"])
    x = frame["increment"].to_numpy()
    pit = np.zeros_like(x)
    if result.model == "WHDP":
        pit = increment_cdf("WHDP", x, delta, row)
    else:
        for eta, lam, weight in population_nodes(result):
            parameters = {"eta": eta, "lambda": lam, "rho": row.get("rho")}
            pit += weight * increment_cdf(
                result.model, x, delta, parameters, grid_size=cdf_grid_size
            )
    if not np.isfinite(pit).all():
        raise ArithmeticError("Nonfinite PIT values.")
    pit = np.clip(pit, pit_clip, 1 - pit_clip)
    n = len(pit)
    sorted_pit = np.sort(pit)
    empirical = (np.arange(1, n + 1) - 0.5) / n
    pp_difference = sorted_pit - empirical
    scores, theory = norm.ppf(sorted_pit), norm.ppf(empirical)
    qq_difference = scores - theory
    ks = kstest(pit, "uniform")
    metrics = {
        "n": n,
        "ks_stat_uniform": float(ks.statistic),
        "ks_pvalue_reference": float(ks.pvalue),
        "pp_rmse": float(np.sqrt(np.mean(pp_difference**2))),
        "pp_mae": float(np.mean(np.abs(pp_difference))),
        "qq_rmse_normal_score": float(np.sqrt(np.mean(qq_difference**2))),
        "qq_mae_normal_score": float(np.mean(np.abs(qq_difference))),
        "pit_mean": float(np.mean(pit)),
    }
    values = frame[["unit", "time", "increment"]].copy()
    values["pit"] = pit
    metadata = {
        "predictive_distribution": (
            "population marginal"
            if result.random_effect != "none"
            else "fitted increment"
        ),
        "ks_interpretation": "Reference only: parameters are fitted; unit clustering and estimated-parameter calibration are not adjusted.",
        "cdf": (
            "normalized positive-increment saddlepoint quadrature"
            if result.model == "TEDP"
            else "exact increment CDF"
        ),
        "pp_quantiles": empirical,
        "sorted_pit": sorted_pit,
        "normal_quantiles": theory,
        "normal_scores": scores,
    }
    return DiagnosticResult(values, metrics, metadata)
