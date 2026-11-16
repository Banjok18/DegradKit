"""Information criteria and ranking on an identical set of increments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .results import FitResult


def information_criteria(loglik: float, k: int, n: int) -> dict:
    if not np.isfinite(loglik) or int(k) != k or k < 0 or int(n) != n or n < 1:
        raise ValueError(
            "Use a finite log likelihood, nonnegative parameter count and positive sample size."
        )
    aic = 2 * k - 2 * loglik
    return {
        "AIC": float(aic),
        "BIC": float(k * np.log(n) - 2 * loglik),
        "AICc": float(aic + 2 * k * (k + 1) / (n - k - 1)) if n > k + 1 else np.inf,
    }


def compare_models(
    results: list[FitResult], *, criterion: str = "AICc"
) -> pd.DataFrame:
    """Return scores, delta scores, normalized IC weights, and convergence flags."""
    if not results or any(not isinstance(result, FitResult) for result in results):
        raise ValueError("Provide a nonempty list of FitResult objects.")
    if criterion not in {"AIC", "BIC", "AICc"}:
        raise ValueError("criterion must be AIC, BIC, or AICc.")
    if len({result.data_signature for result in results}) != 1:
        raise ValueError("Models must be fitted to exactly the same prepared data.")
    rows = []
    for index, result in enumerate(results):
        row = {
            "index": index,
            "model": result.model,
            "time_form": result.time_form,
            "random_effect": result.random_effect,
            "converged": result.converged,
            "loglik": result.loglik,
            "k": result.estimates["k"],
            "n": result.estimates["n"],
        }
        row.update(information_criteria(row["loglik"], row["k"], row["n"]))
        rows.append(row)
    table = (
        pd.DataFrame(rows).sort_values(criterion, kind="stable").reset_index(drop=True)
    )
    for name in ["AIC", "BIC", "AICc"]:
        finite = np.isfinite(table[name])
        minimum = table.loc[finite, name].min() if finite.any() else np.nan
        table["delta_" + name] = table[name] - minimum
    deltas = table["delta_" + criterion].to_numpy()
    weights = np.where(np.isfinite(deltas), np.exp(-0.5 * deltas), 0.0)
    table["weight"] = weights / weights.sum() if weights.sum() else np.nan
    table.attrs["sample_size"] = "number of fitted increments"
    table.attrs["interpretation"] = (
        "IC weights are descriptive, including approximate and penalized fits."
    )
    return table
