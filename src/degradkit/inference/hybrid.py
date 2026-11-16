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


class WHDP_MAP_EM:

    def __init__(self, engine, y: np.ndarray, dL: np.ndarray, wp_enabled: bool):
        self.engine = engine
        self.y = np.asarray(y, dtype=float)
        self.dL = np.asarray(dL, dtype=float)
        self.wp_enabled = bool(wp_enabled)
        self.components = ["WP", "GP", "IGP"]
        self.rho = np.asarray(self.engine.config["rho_components"], dtype=float)
        self.alpha, self.beta = self.engine.get_dirichlet_alpha_beta()
        self.delta = self._initial_delta()
        self.wp = [0.0, 1.0]
        self.gp = [1.0, 1.0]
        self.igp = [1.0, 1.0]
        self._init_component_params()
        self.history_rows = []

    def active_mask(self) -> np.ndarray:
        return np.array([self.wp_enabled, True, True], dtype=bool)

    def active_components(self) -> List[str]:
        return [c for c, ok in zip(self.components, self.active_mask()) if ok]

    def _initial_delta(self) -> np.ndarray:
        if self.wp_enabled:
            return np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)
        return np.array([0.0, 0.5, 0.5], dtype=float)

    def _init_component_params(self) -> None:
        y = self.y
        dL = self.dL
        eta_all = float(np.sum(y) / max(np.sum(dL), TINY))
        resid_all = y - eta_all * dL
        lam_all = float(
            np.sum(dL) / max(np.sum(resid_all**2 / np.maximum(dL, TINY)), TINY)
        )
        self.wp = [eta_all, max(lam_all, TINY)]
        mask = y > 0
        if np.any(mask):
            yp = y[mask]
            dLp = dL[mask]
            eta_pos = float(np.sum(yp) / max(np.sum(dLp), TINY))
            eta_pos = max(eta_pos, TINY)
            resid = yp - eta_pos * dLp
            lam_gp = float(eta_pos**2 * np.sum(dLp) / max(np.sum(resid**2), TINY))
            lam_igp = float(eta_pos**3 * np.sum(dLp) / max(np.sum(resid**2), TINY))
            self.gp = [eta_pos, max(lam_gp, TINY)]
            self.igp = [eta_pos, max(lam_igp, TINY)]
        else:
            self.gp = [1.0, 1.0]
            self.igp = [1.0, 1.0]

    def log_component_matrix(self) -> np.ndarray:
        n = len(self.y)
        logf = np.full((n, 3), -np.inf, dtype=float)
        if self.wp_enabled:
            logf[:, 0] = self.engine.wp_logpdf(self.y, self.dL, self.wp[0], self.wp[1])
        logf[:, 1] = self.engine.gp_logpdf(self.y, self.dL, self.gp[0], self.gp[1])
        logf[:, 2] = self.engine.igp_logpdf(self.y, self.dL, self.igp[0], self.igp[1])
        return logf

    def e_step(self) -> np.ndarray:
        logf = self.log_component_matrix()
        delta = np.clip(self.delta, 1e-15, 1.0)
        delta = delta / np.sum(delta)
        log_delta = np.log(delta)
        log_r = logf + log_delta[None, :]
        log_norm = logsumexp(log_r, axis=1, keepdims=True)
        bad = ~np.isfinite(log_norm[:, 0])
        if np.any(bad):
            raise RuntimeError(
                "Some observations have zero probability under all active WHDP components. Check non-positive increments and WP activation."
            )
        gamma = np.exp(log_r - log_norm)
        gamma = np.where(np.isfinite(gamma), gamma, 0.0)
        return gamma

    def m_step_weights(self, gamma: np.ndarray) -> None:
        Nq = np.sum(gamma, axis=0)
        b = self.beta.copy()
        if not self.wp_enabled:
            n2, n3 = (float(Nq[1]), float(Nq[2]))
            b2, b3 = (float(b[1]), float(b[2]))
            s = n2 + n3 + (b2 + b3) + TINY
            self.delta = np.array([0.0, (n2 + b2) / s, (n3 + b3) / s], dtype=float)
        else:
            s = float(np.sum(Nq) + np.sum(b)) + TINY
            self.delta = np.asarray((Nq + b) / s, dtype=float)
        self.delta = np.clip(self.delta, 0.0, 1.0)
        self.delta = self.delta / max(np.sum(self.delta), TINY)

    def _mstep_component(
        self, component: str, weights: np.ndarray, eta_init: float, lam_init: float
    ) -> Tuple[float, float]:
        if np.sum(weights) < 1e-10:
            return (float(eta_init), float(lam_init))
        eta_unrestricted = component == "WP"
        if eta_unrestricted:
            x0 = np.array(
                [float(eta_init), self.engine.raw_from_positive(lam_init)], dtype=float
            )
        else:
            x0 = np.array(
                [
                    self.engine.raw_from_positive(max(eta_init, TINY)),
                    self.engine.raw_from_positive(lam_init),
                ],
                dtype=float,
            )

        def decode(z: np.ndarray) -> Tuple[float, float]:
            if eta_unrestricted:
                eta = float(z[0])
                lam = self.engine.safe_positive_from_raw(float(z[1]))
            else:
                eta = self.engine.safe_positive_from_raw(float(z[0]))
                lam = self.engine.safe_positive_from_raw(float(z[1]))
            return (eta, lam)

        def nll(z: np.ndarray) -> float:
            try:
                eta, lam = decode(z)
                logp = self.engine.component_logpdf(
                    self.y, self.dL, component, eta, lam
                )
                bad = ~np.isfinite(logp)
                if np.any(bad) and float(np.sum(weights[bad])) > 1e-08:
                    return HUGE
                logp = np.where(np.isfinite(logp), logp, -1e30)
                val = -float(np.sum(weights * logp))
                return val if np.isfinite(val) else HUGE
            except Exception:
                return HUGE

        try:
            res = minimize(
                nll,
                x0,
                method="L-BFGS-B",
                options={
                    "maxiter": int(self.engine.config["mstep_maxiter"]),
                    "ftol": float(self.engine.config["mstep_ftol"]),
                },
            )
            z = res.x if res.x is not None else x0
            eta, lam = decode(z)
        except Exception:
            eta, lam = decode(x0)
        return (float(eta), float(lam))

    def m_step_components(self, gamma: np.ndarray) -> None:
        if self.wp_enabled:
            self.wp = list(
                self._mstep_component("WP", gamma[:, 0], self.wp[0], self.wp[1])
            )
        self.gp = list(self._mstep_component("GP", gamma[:, 1], self.gp[0], self.gp[1]))
        self.igp = list(
            self._mstep_component("IGP", gamma[:, 2], self.igp[0], self.igp[1])
        )

    def loglik(self) -> float:
        logf = self.log_component_matrix()
        delta = np.clip(self.delta, 1e-15, 1.0)
        delta = delta / np.sum(delta)
        log_delta = np.log(delta)
        log_mix = logsumexp(logf + log_delta[None, :], axis=1)
        if not np.all(np.isfinite(log_mix)):
            return -HUGE
        return float(np.sum(log_mix))

    def record(self, iteration: int, loglik: float, delta_loglik: float) -> None:
        self.history_rows.append(
            {
                "iter": int(iteration),
                "loglik": float(loglik),
                "delta_loglik": float(delta_loglik),
                "delta_WP": float(self.delta[0]),
                "delta_GP": float(self.delta[1]),
                "delta_IGP": float(self.delta[2]),
                "eta_WP": float(self.wp[0]) if self.wp_enabled else np.nan,
                "lambda_WP": float(self.wp[1]) if self.wp_enabled else np.nan,
                "eta_GP": float(self.gp[0]),
                "lambda_GP": float(self.gp[1]),
                "eta_IGP": float(self.igp[0]),
                "lambda_IGP": float(self.igp[1]),
            }
        )

    def run(self) -> Dict[str, Any]:
        ll_old = self.loglik()
        self.record(0, ll_old, np.inf)
        converged = False
        for it in range(1, int(self.engine.config["em_max_iter"]) + 1):
            gamma = self.e_step()
            self.m_step_weights(gamma)
            self.m_step_components(gamma)
            ll_new = self.loglik()
            diff = ll_new - ll_old
            self.record(it, ll_new, diff)
            if abs(diff) < float(self.engine.config["em_tol"]):
                converged = True
                break
            ll_old = ll_new
        return {
            "loglik": float(self.history_rows[-1]["loglik"]),
            "converged": converged,
            "n_iter": int(self.history_rows[-1]["iter"]),
            "delta": self.delta.copy(),
            "wp": self.wp[:],
            "gp": self.gp[:],
            "igp": self.igp[:],
            "wp_enabled": self.wp_enabled,
            "active_components": self.active_components(),
            "history": pd.DataFrame(self.history_rows),
            "alpha": self.alpha.copy(),
            "beta": self.beta.copy(),
        }


class HybridEngine:

    def __init__(self, config):
        self.config = config

    def Lambda(self, t: np.ndarray | float, d: float, form: str) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if form == "linear":
            return np.maximum(t, 0.0)
        if form == "power":
            return np.maximum(t, 0.0) ** d
        if form == "exp":
            z = np.clip(d * t, -60, 60)
            return np.expm1(z)
        raise ValueError(f"Unknown time-scale form: {form}")

    def delta_lambda_from_df(self, df: pd.DataFrame, d: float, form: str) -> np.ndarray:
        dL = self.Lambda(df["time"].values.astype(float), d, form) - self.Lambda(
            df["previous_time"].values.astype(float), d, form
        )
        return np.maximum(dL, TINY)

    def g_timescale(self, t: np.ndarray, d: float, form: str) -> np.ndarray:
        return self.Lambda(t, d, form)

    def profile_sse_for_unit(
        self, t: np.ndarray, y: np.ndarray, d: float, form: str
    ) -> Tuple[float, int]:
        g = self.g_timescale(t, d, form)
        denom = float(np.dot(g, g)) + TINY
        a_hat = float(np.dot(y, g) / denom)
        r = y - a_hat * g
        sse = float(np.dot(r, r))
        return (sse, len(t))

    def ic_from_sse(self, sse: float, n: int, k: int) -> Tuple[float, float, float]:
        n = int(n)
        k = int(k)
        mse = sse / max(n, 1)
        mse = max(mse, 1e-300)
        aic = 2.0 * k + n * np.log(mse)
        bic = k * np.log(max(n, 2)) + n * np.log(mse)
        aicc = aic + 2.0 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.inf
        return (float(aic), float(bic), float(aicc))

    def estimate_d_global_profile(self, df: pd.DataFrame, form: str) -> Dict[str, Any]:
        min_pts = int(self.config["min_points_per_unit_for_d"])
        if form == "power":
            d_lo, d_hi = self.config["d_bounds_power"]
        elif form == "exp":
            d_lo, d_hi = self.config["d_bounds_exp"]
        else:
            return {
                "time_form": "linear",
                "d": 1.0,
                "SSE": np.nan,
                "AIC": np.nan,
                "BIC": np.nan,
                "AICc": np.nan,
                "n_obs": int(len(df)),
                "n_units": int(df["unit"].nunique()),
                "k": 0,
                "success": True,
                "message": "Linear model uses fixed d=1.",
            }
        groups = []
        for _, g in df.groupby("unit"):
            t = g["time"].astype(float).values
            y = g["degradation"].astype(float).values
            mask = t > 0
            t = t[mask]
            y = y[mask]
            if len(t) >= min_pts:
                groups.append((t, y))
        if not groups:
            return {
                "time_form": form,
                "d": float(self.config["d_fallback"]),
                "SSE": np.nan,
                "AIC": np.nan,
                "BIC": np.nan,
                "AICc": np.nan,
                "n_obs": 0,
                "n_units": 0,
                "k": 0,
                "success": False,
                "message": "No valid units for d-stage.",
            }

        def sse_of_d(d: float) -> float:
            if not np.isfinite(d) or d <= 0:
                return 1e300
            sse = 0.0
            for t, y in groups:
                sse_i, _ = self.profile_sse_for_unit(t, y, d, form)
                sse += sse_i
            return float(sse)

        res = minimize_scalar(sse_of_d, method="bounded", bounds=(d_lo, d_hi))
        d_hat = float(res.x)
        sse_hat = float(res.fun)
        n_obs = int(sum((len(t) for t, _ in groups)))
        n_units = int(len(groups))
        k = n_units + 1
        aic, bic, aicc = self.ic_from_sse(sse_hat, n_obs, k)
        return {
            "time_form": form,
            "d": d_hat,
            "SSE": sse_hat,
            "AIC": aic,
            "BIC": bic,
            "AICc": aicc,
            "n_obs": n_obs,
            "n_units": n_units,
            "k": k,
            "success": bool(getattr(res, "success", True)),
            "message": str(getattr(res, "message", "")),
        }

    def wp_logpdf(
        self, dy: np.ndarray, dL: np.ndarray, eta: float, lam: float
    ) -> np.ndarray:
        dy = np.asarray(dy, dtype=float)
        dL = np.maximum(np.asarray(dL, dtype=float), TINY)
        lam = max(float(lam), TINY)
        return (
            0.5 * (np.log(lam) - np.log(2.0 * np.pi * dL))
            - 0.5 * lam * (dy - eta * dL) ** 2 / dL
        )

    def gp_logpdf(
        self, dy: np.ndarray, dL: np.ndarray, eta: float, lam: float
    ) -> np.ndarray:
        dy = np.asarray(dy, dtype=float)
        dL = np.maximum(np.asarray(dL, dtype=float), TINY)
        eta = max(float(eta), TINY)
        lam = max(float(lam), TINY)
        out = np.full_like(dy, -np.inf, dtype=float)
        valid = dy > 0
        if not np.any(valid):
            return out
        x = dy[valid]
        shape = lam * dL[valid]
        scale = eta / lam
        out[valid] = (
            (shape - 1.0) * np.log(x)
            - x / scale
            - gammaln(shape)
            - shape * np.log(scale)
        )
        return out

    def igp_logpdf(
        self, dy: np.ndarray, dL: np.ndarray, eta: float, lam: float
    ) -> np.ndarray:
        dy = np.asarray(dy, dtype=float)
        dL = np.maximum(np.asarray(dL, dtype=float), TINY)
        eta = max(float(eta), TINY)
        lam = max(float(lam), TINY)
        out = np.full_like(dy, -np.inf, dtype=float)
        valid = dy > 0
        if not np.any(valid):
            return out
        x = dy[valid]
        mean = eta * dL[valid]
        shape = lam * dL[valid] ** 2
        logcoef = 0.5 * (np.log(shape) - np.log(2.0 * np.pi) - 3.0 * np.log(x))
        expo = -shape * (x - mean) ** 2 / (2.0 * mean**2 * x)
        expo = np.clip(expo, -700, 50)
        out[valid] = logcoef + expo
        return out

    def component_logpdf(
        self, dy: np.ndarray, dL: np.ndarray, component: str, eta: float, lam: float
    ) -> np.ndarray:
        if component == "WP":
            return self.wp_logpdf(dy, dL, eta, lam)
        if component == "GP":
            return self.gp_logpdf(dy, dL, eta, lam)
        if component == "IGP":
            return self.igp_logpdf(dy, dL, eta, lam)
        raise ValueError(f"Unknown component: {component}")

    def safe_positive_from_raw(self, u: float) -> float:
        c = float(self.config["log_param_clip"])
        return float(np.exp(np.clip(float(u), -c, c)))

    def raw_from_positive(self, x: float) -> float:
        return float(np.log(max(float(x), TINY)))

    def information_criteria(
        self, loglik: float, n: int, k: int
    ) -> Tuple[float, float, float]:
        if not np.isfinite(loglik):
            return (np.inf, np.inf, np.inf)
        n = max(int(n), 1)
        aic = 2 * k - 2 * loglik
        bic = k * np.log(n) - 2 * loglik
        aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.inf
        return (float(aic), float(bic), float(aicc))

    def count_free_params(self, active_components: List[str], include_d: bool) -> int:
        k = max(len(active_components) - 1, 0) + 2 * len(active_components)
        if include_d:
            k += 1
        return int(k)

    def get_dirichlet_alpha_beta(self) -> Tuple[np.ndarray, np.ndarray]:
        pr = self.config["dirichlet_prior"]
        if "alpha" in pr:
            alpha = np.asarray(pr["alpha"], dtype=float)
        else:
            kappa = float(pr["kappa"])
            m = np.asarray(pr["m"], dtype=float)
            m = m / np.sum(m)
            alpha = kappa * m
        beta = np.maximum(alpha - 1.0, 0.0)
        return (alpha, beta)

    def should_enable_wp(self, df: pd.DataFrame) -> bool:
        y = df["increment"].values.astype(float)
        has_nonpositive = bool(np.any(y <= 0))
        if has_nonpositive:
            return True
        return bool(self.config["allow_wp_when_all_positive"])

    def estimate_whdp_for_time_form(
        self, df: pd.DataFrame, case_name: str, form: str, d: float
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        y = df["increment"].values.astype(float)
        dL = self.delta_lambda_from_df(df, d, form)
        wp_enabled = self.should_enable_wp(df)
        em = WHDP_MAP_EM(self, y, dL, wp_enabled=wp_enabled)
        res = em.run()
        n = int(len(df))
        k = self.count_free_params(res["active_components"], include_d=form != "linear")
        aic, bic, aicc = self.information_criteria(res["loglik"], n, k)
        row = {
            "case": case_name,
            "model": "WHDP",
            "time_form": form,
            "random_effect_location": "none",
            "random_effect_dist_eta": "",
            "random_effect_dist_lambda": "",
            "converged": bool(res["converged"]),
            "loglik": float(res["loglik"]),
            "k": int(k),
            "n": int(n),
            "AIC": float(aic),
            "BIC": float(bic),
            "AICc": float(aicc),
            "rho_components": json.dumps(
                self.config["rho_components"], ensure_ascii=False
            ),
            "d": float(d),
            "wp_enabled": bool(res["wp_enabled"]),
            "active_components": ",".join(res["active_components"]),
            "delta_WP": float(res["delta"][0]),
            "delta_GP": float(res["delta"][1]),
            "delta_IGP": float(res["delta"][2]),
            "eta_WP": float(res["wp"][0]) if res["wp_enabled"] else np.nan,
            "lambda_WP": float(res["wp"][1]) if res["wp_enabled"] else np.nan,
            "eta_GP": float(res["gp"][0]),
            "lambda_GP": float(res["gp"][1]),
            "eta_IGP": float(res["igp"][0]),
            "lambda_IGP": float(res["igp"][1]),
            "details_json": json.dumps(
                {
                    "em_iter": int(res["n_iter"]),
                    "em_tol": self.config["em_tol"],
                    "dirichlet_alpha": res["alpha"].tolist(),
                    "dirichlet_beta": res["beta"].tolist(),
                },
                ensure_ascii=False,
            ),
        }
        hist = res["history"].copy()
        hist.insert(0, "case", case_name)
        hist.insert(1, "time_form", form)
        hist.insert(2, "d", float(d))
        return (row, hist)

    def estimate_whdp_linear_fixed(
        self, df: pd.DataFrame
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        return self.estimate_whdp_for_time_form(df, "linear_fixed", "linear", 1.0)
