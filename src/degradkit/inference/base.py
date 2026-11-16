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


class NumericalEngine:

    def __init__(self, config):
        self.config = config

    def sigmoid(self, x: np.ndarray | float) -> np.ndarray | float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

    def logit(self, p: float) -> float:
        p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
        return math.log(p / (1.0 - p))

    def bounded_from_raw(self, raw: float, lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * self.sigmoid(raw))

    def raw_from_bounded(self, x: float, lo: float, hi: float) -> float:
        x = float(np.clip(x, lo + 1e-12, hi - 1e-12))
        p = (x - lo) / (hi - lo)
        return self.logit(p)

    def positive_from_raw(self, raw: float) -> float:
        c = float(self.config["log_param_clip"])
        return float(np.exp(np.clip(raw, -c, c)))

    def raw_from_positive(self, x: float) -> float:
        return float(np.log(max(float(x), TINY)))

    def decode_d(self, raw_d: float, form: str) -> float:
        if form == "linear":
            return 1.0
        lo, hi = (
            self.config["d_bounds_power"]
            if form == "power"
            else self.config["d_bounds_exp"]
        )
        return self.bounded_from_raw(raw_d, lo, hi)

    def encode_d(self, d: float, form: str) -> float:
        if form == "linear":
            return 0.0
        lo, hi = (
            self.config["d_bounds_power"]
            if form == "power"
            else self.config["d_bounds_exp"]
        )
        return self.raw_from_bounded(d, lo, hi)

    def Lambda(self, t: np.ndarray, d: float, form: str) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if form == "linear":
            return np.maximum(t, 0.0)
        if form == "power":
            return np.maximum(t, 0.0) ** d
        if form == "exp":
            z = np.clip(d * t, -60, 60)
            return np.expm1(z)
        raise ValueError(f"Unknown time-scale form: {form}")

    def delta_lambda(
        self, t: np.ndarray, t_prev: np.ndarray, d: float, form: str
    ) -> np.ndarray:
        dL = self.Lambda(t, d, form) - self.Lambda(t_prev, d, form)
        return np.maximum(dL, TINY)

    def info_criteria(
        self, loglik: float, k: int, n: int
    ) -> Tuple[float, float, float]:
        if not np.isfinite(loglik):
            return (np.inf, np.inf, np.inf)
        n = max(int(n), 1)
        aic = 2 * k - 2 * loglik
        bic = k * np.log(n) - 2 * loglik
        aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.inf
        return (float(aic), float(bic), float(aicc))

    def normal_sd_from_cv(
        self, mean: float, cv: float, positive: bool = False
    ) -> float:
        base = abs(float(mean))
        if positive:
            base = max(base, TINY)
        else:
            base = max(base, 1.0 if base < TINY else base)
        return max(float(cv) * base, TINY)

    def lognormal_mu_sigma(self, mean: float, cv: float) -> Tuple[float, float]:
        mean = max(float(mean), TINY)
        cv = max(float(cv), self.config["min_cv"])
        sigma2 = math.log(1.0 + cv**2)
        sigma = math.sqrt(sigma2)
        mu = math.log(mean) - 0.5 * sigma2
        return (mu, sigma)

    def gamma_shape_scale(self, mean: float, cv: float) -> Tuple[float, float]:
        mean = max(float(mean), TINY)
        cv = max(float(cv), self.config["min_cv"])
        shape = 1.0 / cv**2
        scale = mean / shape
        return (shape, scale)

    def ig_shape_from_mean_cv(self, mean: float, cv: float) -> float:
        mean = max(float(mean), TINY)
        cv = max(float(cv), self.config["min_cv"])
        return mean / cv**2

    def re_ppf(
        self, p: np.ndarray, dist: str, mean: float, cv: float, positive: bool
    ) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        p = np.clip(
            p, self.config["quadrature_prob_low"], self.config["quadrature_prob_high"]
        )
        cv = max(float(cv), self.config["min_cv"])
        if dist == "normal":
            sd = self.normal_sd_from_cv(mean, cv, positive=positive)
            if positive:
                a = (0.0 - mean) / sd
                cdf0 = norm.cdf(a)
                pp = cdf0 + p * (1.0 - cdf0)
                x = norm.ppf(pp, loc=mean, scale=sd)
                return np.maximum(x, TINY)
            return norm.ppf(p, loc=mean, scale=sd)
        if dist == "lognormal":
            mu, sigma = self.lognormal_mu_sigma(mean, cv)
            return sp_lognorm.ppf(p, s=sigma, scale=math.exp(mu))
        if dist == "gamma":
            shape, scale = self.gamma_shape_scale(mean, cv)
            return sp_gamma.ppf(p, a=shape, scale=scale)
        if dist == "inverse_gaussian":
            m = max(float(mean), TINY)
            shape = self.ig_shape_from_mean_cv(m, cv)
            scipy_mu = m / shape
            return sp_invgauss.ppf(p, mu=scipy_mu, scale=shape)
        raise ValueError(f"Unknown random-effect distribution: {dist}")

    def quadrature_nodes(
        self, dist: str, mean: float, cv: float, n_nodes: int, positive: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        probs = np.linspace(
            self.config["quadrature_prob_low"],
            self.config["quadrature_prob_high"],
            int(n_nodes),
        )
        nodes = self.re_ppf(probs, dist, mean, cv, positive=positive)
        nodes = np.asarray(nodes, dtype=float)
        nodes = nodes[np.isfinite(nodes)]
        if len(nodes) == 0:
            raise ValueError("No valid quadrature nodes.")
        weights = np.ones(len(nodes), dtype=float) / len(nodes)
        return (nodes, weights)

    def optimize_with_restarts(
        self, obj_fun, x0: np.ndarray, args: tuple, seed: int = None
    ) -> Tuple[np.ndarray, float, bool, str, int, int]:
        rng = np.random.default_rng(self.config["seed"] if seed is None else seed)
        best = None
        options = {
            "maxiter": int(self.config["maxiter"]),
            "ftol": float(self.config["ftol"]),
            "gtol": float(self.config["gtol"]),
        }
        for r in range(int(self.config["n_restarts"])):
            if r == 0:
                start = x0.copy()
            else:
                start = x0 + rng.normal(
                    0.0, float(self.config["restart_scale"]), size=len(x0)
                )
            try:
                res = minimize(
                    lambda z: obj_fun(z, *args),
                    start,
                    method=self.config["optimizer_method"],
                    options=options,
                )
                val = float(res.fun) if np.isfinite(res.fun) else HUGE
                out = (
                    np.asarray(res.x, dtype=float),
                    val,
                    bool(res.success),
                    str(res.message),
                    int(getattr(res, "nit", -1)),
                    int(getattr(res, "nfev", -1)),
                )
            except Exception as e:
                out = (start, HUGE, False, repr(e), -1, -1)
            if best is None or out[1] < best[1]:
                best = out
        return best
