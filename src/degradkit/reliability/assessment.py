"""Analytic, moment-approximate, and grid Monte Carlo lifetime calculations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.special import log_ndtr
from scipy.stats import norm, gamma, invgauss

from ..models.distributions import operational_time, population_nodes, _weights
from ..results import FitResult, ReliabilityResult
from .monte_carlo import HybridFirstPassage


def _base_cdf(model, time, eta, lam, rho, form, d, threshold):
    s = operational_time(time, form=form, d=d)
    answer = np.zeros_like(s)
    positive = s > 0
    q = s[positive]
    if model == "WP":
        scale = np.sqrt(q / lam)
        first = log_ndtr((eta * q - threshold) / scale)
        second = 2 * eta * threshold * lam + log_ndtr(-(eta * q + threshold) / scale)
        answer[positive] = np.exp(np.logaddexp(first, second))
    elif model == "GP":
        answer[positive] = gamma.sf(threshold, a=lam * q, scale=eta / lam)
    elif model == "IGP":
        answer[positive] = invgauss.sf(threshold, mu=eta / (lam * q), scale=lam * q**2)
    elif model == "TEDP":
        if eta <= 0:
            raise ValueError(
                "The normal lifetime approximation requires positive drift."
            )
        z = np.sqrt(lam / eta**rho) * (eta * np.sqrt(q) - threshold / np.sqrt(q))
        answer[positive] = norm.cdf(z)
    else:
        raise ValueError("Unknown process family.")
    return np.clip(answer, 0, 1)


def _normal_hybrid(time, row, threshold):
    families, weights = _weights(row)
    answer = np.zeros_like(time)
    for family, rho, weight in zip(families, [0, 2, 3], weights):
        if weight <= 0:
            continue
        eta, lam = row["eta_" + family], row["lambda_" + family]
        if eta <= 0:
            raise ValueError(
                "The WHDP reference approximation requires positive active component drifts; use monte_carlo."
            )
        answer += weight * _base_cdf(
            "TEDP", time, eta, lam, rho, row["time_form"], row["d"], threshold
        )
    return answer


def assess_reliability(
    result: FitResult,
    times,
    threshold: float,
    *,
    probabilities=(0.1, 0.5, 0.9),
    method: str = "auto",
    n_paths: int = 10000,
    step_size: float = 0.05,
    max_steps: int | None = None,
    seed: int = 20260530,
    interpolate_crossing: bool = True,
) -> ReliabilityResult:
    """Return lifetime CDF, survival, numerical PDF, quantiles, and restricted mean.

    WP/GP/IGP use analytic conditional laws. TEDP and the default positive-drift
    WHDP reference use moment approximations. WHDP also supports grid Monte Carlo.
    """
    if not isinstance(result, FitResult):
        raise TypeError("result must be a FitResult.")
    t = np.asarray(times, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 3
        or not np.isfinite(t).all()
        or t[0] != 0
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError(
            "times must be a strictly increasing finite one-dimensional grid starting at zero, with at least three points."
        )
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(
            "threshold must be finite and positive in the prepared degradation units."
        )
    probabilities = np.asarray(probabilities, dtype=float)
    if (
        probabilities.ndim != 1
        or not np.isfinite(probabilities).all()
        or ((probabilities <= 0) | (probabilities >= 1)).any()
    ):
        raise ValueError("Quantile probabilities must lie in (0, 1).")
    if method not in {"auto", "analytic", "normal", "monte_carlo"}:
        raise ValueError("method must be auto, analytic, normal, or monte_carlo.")
    row = result.estimates
    if method == "auto":
        method = "analytic" if result.model in {"WP", "GP", "IGP"} else "normal"
        if result.model == "WHDP":
            families, weights = _weights(row)
            if any(
                w > 0 and row["eta_" + family] <= 0
                for family, w in zip(families, weights)
            ):
                method = "monte_carlo"
    if method == "analytic" and result.model not in {"WP", "GP", "IGP"}:
        raise ValueError("Analytic lifetime laws are implemented for WP, GP, and IGP.")
    if method == "normal" and result.model not in {"TEDP", "WHDP"}:
        raise ValueError("normal is the source approximation for TEDP and WHDP.")
    if method == "monte_carlo" and result.model != "WHDP":
        raise ValueError("The retained pathwise Monte Carlo engine is for WHDP.")
    metadata = {
        "threshold": float(threshold),
        "horizon": float(t[-1]),
        "full_mean_reported": False,
        "density": "finite differences of the lifetime CDF",
        "random_effect_quadrature": result.random_effect != "none",
    }
    if method == "monte_carlo":
        if (
            not np.isfinite(step_size)
            or step_size <= 0
            or int(n_paths) != n_paths
            or n_paths < 1
        ):
            raise ValueError("Use a positive step_size and a positive integer n_paths.")
        end = float(operational_time(t[-1], form=result.time_form, d=row["d"]))
        steps = int(math.ceil(end / step_size)) if max_steps is None else max_steps
        if int(steps) != steps or steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        if steps * step_size < end * (1 - 1e-12):
            raise ValueError(
                "The simulation horizon is shorter than the requested time grid."
            )
        settings = {
            "failure_threshold": threshold,
            "mcs": {
                "n_samples": n_paths,
                "d_tau": step_size,
                "max_steps": steps,
                "seed": seed,
                "print_progress": False,
                "interpolate_crossing": interpolate_crossing,
            },
        }
        engine = HybridFirstPassage(settings)
        record = engine.sample_whdp_lifetimes_mcs(pd.Series(row), 0)
        cdf = engine.cdf_from_lifetimes(t, record["lifetimes"], n_paths)
        metadata.update(
            {k: v for k, v in record.items() if k not in {"lifetimes", "lifetimes_tau"}}
        )
        metadata["interpretation"] = (
            "Finite-step WHDP: a component is independently redrawn at every operational-time step; step size defines the simulated approximation."
        )
        metadata["interpolate_crossing"] = bool(interpolate_crossing)
        label = "WHDP_grid_monte_carlo"
    elif result.model == "WHDP":
        cdf = _normal_hybrid(t, row, threshold)
        label = "WHDP_normal_reference_approximation"
        metadata["interpretation"] = (
            "Weighted component moment approximation; not an exact first-passage law for the stepwise mixture."
        )
    else:
        cdf = np.zeros_like(t)
        for eta, lam, weight in population_nodes(result):
            cdf += weight * _base_cdf(
                result.model,
                t,
                eta,
                lam,
                row.get("rho"),
                result.time_form,
                row["d"],
                threshold,
            )
        label = (
            "analytic_with_quantile_marginalization"
            if result.random_effect != "none"
            else "analytic"
        )
        if result.model == "TEDP":
            label = "TEDP_normal_approximation"
        metadata["interpretation"] = (
            "Normal moment approximation."
            if result.model == "TEDP"
            else "Exact conditional process law; random effects, when present, are integrated numerically."
        )
    if not np.isfinite(cdf).all():
        raise ArithmeticError("Nonfinite lifetime probabilities.")
    cdf = np.maximum.accumulate(np.clip(cdf, 0, 1))
    survival = 1 - cdf
    density = np.maximum(np.gradient(cdf, t, edge_order=2), 0)
    quantiles = [
        float(np.interp(p, cdf, t)) if p <= cdf[-1] else np.nan for p in probabilities
    ]
    curves = pd.DataFrame({"time": t, "cdf": cdf, "survival": survival, "pdf": density})
    if method == "monte_carlo":
        curves["cdf_mc_standard_error"] = np.sqrt(cdf * (1 - cdf) / n_paths)
    metadata["cdf_at_horizon"] = float(cdf[-1])
    metadata["tail_mass_at_horizon"] = float(survival[-1])
    metadata["quantiles_beyond_horizon"] = [
        float(p) for p in probabilities if p > cdf[-1]
    ]
    return ReliabilityResult(
        curves,
        pd.Series(quantiles, index=probabilities, name="lifetime"),
        float(trapezoid(survival, t)),
        label,
        metadata,
    )
