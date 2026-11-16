"""Numerical routines retained from the author-supplied scripts."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, logsumexp
from scipy.stats import (
    norm,
    gamma as sp_gamma,
    lognorm as sp_lognorm,
    invgauss as sp_invgauss,
)

TINY = 1e-12
HUGE = 1e80


class HybridFirstPassage:

    def __init__(self, config):
        self.config = config

    def InverseLambda(self, tau: np.ndarray | float, d: float, form: str) -> np.ndarray:
        tau = np.asarray(tau, dtype=float)
        tau = np.maximum(tau, 0.0)
        form = str(form)
        if form == "linear":
            return tau
        if form == "power":
            return tau ** (1.0 / float(d))
        if form == "exp":
            return np.log1p(tau) / float(d)
        return tau ** (1.0 / float(d))

    def case_d(self, row: pd.Series) -> float:
        case = str(row.get("case", ""))
        form = str(row.get("time_form", "linear"))
        if case == "linear_fixed" or form == "linear":
            return 1.0
        d = row.get("d", np.nan)
        return float(d) if np.isfinite(float(d)) else 1.0

    def sample_whdp_lifetimes_mcs(
        self, row: pd.Series, row_index: int
    ) -> Dict[str, Any]:
        mcfg = self.config["mcs"]
        n_samples = int(mcfg["n_samples"])
        d_tau = float(mcfg["d_tau"])
        max_steps = int(mcfg["max_steps"])
        omega = float(self.config["failure_threshold"])
        seed = int(mcfg["seed"]) + int(row_index)
        rng = np.random.default_rng(seed)
        d = self.case_d(row)
        form = str(row.get("time_form", "linear"))
        deltas = np.array(
            [
                float(row.get("delta_WP", 0.0)),
                float(row.get("delta_GP", 0.0)),
                float(row.get("delta_IGP", 0.0)),
            ],
            dtype=float,
        )
        deltas = np.maximum(deltas, 0.0)
        if deltas.sum() <= TINY:
            raise ValueError("Invalid WHDP mixture weights: all deltas are zero.")
        deltas = deltas / deltas.sum()
        eta_wp = float(row.get("eta_WP", 0.0))
        lam_wp = float(row.get("lambda_WP", 1.0))
        eta_gp = float(row["eta_GP"])
        lam_gp = float(row["lambda_GP"])
        eta_igp = float(row["eta_IGP"])
        lam_igp = float(row["lambda_IGP"])
        if not np.isfinite(eta_wp) or not np.isfinite(lam_wp) or lam_wp <= 0:
            deltas[0] = 0.0
            deltas = deltas / deltas.sum()
            eta_wp = 0.0
            lam_wp = 1.0
        wp_mean = eta_wp * d_tau
        wp_std = math.sqrt(d_tau / max(lam_wp, TINY))
        gp_shape = max(lam_gp * d_tau, TINY)
        gp_scale = eta_gp / lam_gp
        igp_mean = max(eta_igp * d_tau, TINY)
        igp_scale = max(lam_igp * d_tau**2, TINY)
        current_y = np.zeros(n_samples, dtype=float)
        current_tau = np.zeros(n_samples, dtype=float)
        lifetimes_tau = np.full(n_samples, np.nan, dtype=float)
        active = np.ones(n_samples, dtype=bool)
        n_failed = 0
        for step in range(1, max_steps + 1):
            active_idx = np.where(active)[0]
            n_active = len(active_idx)
            if n_active == 0:
                break
            y_prev = current_y[active_idx].copy()
            choices = rng.choice(3, size=n_active, p=deltas)
            inc = np.zeros(n_active, dtype=float)
            mask_wp = choices == 0
            if np.any(mask_wp):
                inc[mask_wp] = rng.normal(
                    loc=wp_mean, scale=wp_std, size=int(np.sum(mask_wp))
                )
            mask_gp = choices == 1
            if np.any(mask_gp):
                inc[mask_gp] = rng.gamma(
                    shape=gp_shape, scale=gp_scale, size=int(np.sum(mask_gp))
                )
            mask_igp = choices == 2
            if np.any(mask_igp):
                inc[mask_igp] = rng.wald(
                    mean=igp_mean, scale=igp_scale, size=int(np.sum(mask_igp))
                )
            y_new = y_prev + inc
            tau_new = current_tau[active_idx] + d_tau
            failed_local = y_new >= omega
            if np.any(failed_local):
                failed_idx = active_idx[failed_local]
                if bool(mcfg.get("interpolate_crossing", True)):
                    denom = np.maximum(y_new[failed_local] - y_prev[failed_local], TINY)
                    frac = np.clip((omega - y_prev[failed_local]) / denom, 0.0, 1.0)
                    tau_fail = current_tau[failed_idx] + frac * d_tau
                else:
                    tau_fail = tau_new[failed_local]
                lifetimes_tau[failed_idx] = tau_fail
                active[failed_idx] = False
                n_failed += len(failed_idx)
            still_active_local = ~failed_local
            if np.any(still_active_local):
                still_idx = active_idx[still_active_local]
                current_y[still_idx] = y_new[still_active_local]
                current_tau[still_idx] = tau_new[still_active_local]
            if (
                bool(mcfg.get("print_progress", True))
                and step % int(mcfg["progress_every_steps"]) == 0
            ):
                print(
                    f"    Step {step:>7d}/{max_steps}, failed={n_failed}/{n_samples}, active={int(np.sum(active))}"
                )
        valid = np.isfinite(lifetimes_tau)
        lifetime_tau_valid = lifetimes_tau[valid]
        lifetime_t_valid = self.InverseLambda(lifetime_tau_valid, d, form)
        lifetime_t_valid = lifetime_t_valid[np.isfinite(lifetime_t_valid)]
        lifetime_t_valid = np.sort(lifetime_t_valid)
        tau_max = d_tau * max_steps
        t_max_simulated = float(self.InverseLambda(np.array([tau_max]), d, form)[0])
        result = {
            "lifetimes": lifetime_t_valid,
            "lifetimes_tau": lifetime_tau_valid,
            "n_samples": int(n_samples),
            "n_failed": int(len(lifetime_t_valid)),
            "n_censored": int(n_samples - len(lifetime_t_valid)),
            "failure_fraction": float(len(lifetime_t_valid) / max(n_samples, 1)),
            "tau_max_simulated": float(tau_max),
            "t_max_simulated": t_max_simulated,
            "seed": seed,
            "d_tau": float(d_tau),
            "max_steps": int(max_steps),
        }
        return result

    def cdf_from_lifetimes(
        self, t_grid: np.ndarray, lifetimes: np.ndarray, n_total: int
    ) -> np.ndarray:
        lifetimes = np.asarray(lifetimes, dtype=float)
        lifetimes = np.sort(lifetimes[np.isfinite(lifetimes)])
        if len(lifetimes) == 0:
            return np.zeros_like(t_grid, dtype=float)
        counts = np.searchsorted(lifetimes, t_grid, side="right")
        return np.clip(counts / max(int(n_total), 1), 0.0, 1.0)
