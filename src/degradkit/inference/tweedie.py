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
from .base import NumericalEngine


class TweedieEngine(NumericalEngine):

    def __init__(self, config):
        self.config = config

    def decode_rho(self, raw_rho: float) -> float:
        lo, hi = self.config["rho_bounds"]
        rho = self.bounded_from_raw(raw_rho, lo, hi)
        if abs(rho - 1.0) < 1e-06:
            rho += 1e-06
        if abs(rho - 2.0) < 1e-06:
            rho += 1e-06
        return float(rho)

    def encode_rho(self, rho: float) -> float:
        lo, hi = self.config["rho_bounds"]
        return self.raw_from_bounded(rho, lo, hi)

    def tedp_logpdf_increment(
        self,
        dy: np.ndarray,
        dL: np.ndarray,
        rho: float,
        eta: float | np.ndarray,
        lam: float | np.ndarray,
    ) -> np.ndarray:
        x = np.asarray(dy, dtype=float)
        deltaL = np.asarray(dL, dtype=float)
        x = np.maximum(x, TINY)
        deltaL = np.maximum(deltaL, TINY)
        rho = float(rho)
        lam_arr = np.maximum(np.asarray(lam, dtype=float), self.config["min_lambda"])
        eta_arr = np.maximum(np.asarray(eta, dtype=float), self.config["min_eta"])
        log_term1 = (
            np.log(lam_arr)
            - np.log(2.0 * np.pi)
            - (1.0 - rho) * np.log(deltaL)
            - rho * np.log(x)
        )
        log_sqrt = 0.5 * log_term1
        if abs(rho - 1.0) < 1e-05:
            D = 2.0 * x / deltaL * np.log(x / (eta_arr * deltaL)) - (
                x / deltaL - eta_arr
            )
        elif abs(rho - 2.0) < 1e-05:
            D = 2.0 * (np.log(eta_arr * deltaL / x) + x / (eta_arr * deltaL) - 1.0)
        else:
            log_eta = np.log(eta_arr)
            log_xdl = np.log(x) - np.log(deltaL)
            eta_1_rho = np.exp(np.clip((1.0 - rho) * log_eta, -700, 700))
            eta_2_rho = np.exp(np.clip((2.0 - rho) * log_eta, -700, 700))
            xdl_2_rho = np.exp(np.clip((2.0 - rho) * log_xdl, -700, 700))
            denom1 = 1.0 - rho
            denom2 = 2.0 - rho
            denom12 = denom1 * denom2
            term_a = xdl_2_rho / denom12
            term_b = x * eta_1_rho / (deltaL * denom1)
            term_c = eta_2_rho / denom2
            D = 2.0 * (term_a - term_b + term_c)
        expo = -0.5 * lam_arr * deltaL * D
        expo = np.clip(expo, -700, 50)
        logp = log_sqrt + expo
        return np.where(dy > 0, logp, -np.inf)

    def tedp_unit_loglik(
        self, dy: np.ndarray, dL: np.ndarray, rho: float, eta: float, lam: float
    ) -> float:
        ll = self.tedp_logpdf_increment(dy, dL, rho, eta, lam)
        if not np.all(np.isfinite(ll)):
            return -HUGE
        return float(np.sum(ll))

    def initial_eta_lambda(
        self, df: pd.DataFrame, form: str, d: float, rho: float
    ) -> Tuple[float, float]:
        dy = df["increment"].values.astype(float)
        dL = self.delta_lambda(df["time"].values, df["previous_time"].values, d, form)
        eta = float(np.sum(dy) / np.sum(dL))
        eta = max(eta, self.config["min_eta"])
        resid = dy - eta * dL
        lam = float(eta**rho * np.sum(dL) / max(np.sum(resid**2), TINY))
        lam = max(lam, self.config["min_lambda"])
        return (eta, lam)

    def tedp_fixed_nll_given_rho(
        self, raw: np.ndarray, df: pd.DataFrame, form: str, estimate_d: bool, rho: float
    ) -> float:
        try:
            eta = self.positive_from_raw(float(raw[0]))
            lam = self.positive_from_raw(float(raw[1]))
            d = self.decode_d(float(raw[2]), form) if estimate_d else 1.0
            dy = df["increment"].values.astype(float)
            dL = self.delta_lambda(
                df["time"].values, df["previous_time"].values, d, form
            )
            ll = self.tedp_logpdf_increment(dy, dL, rho, eta, lam)
            if not np.all(np.isfinite(ll)):
                return HUGE
            return -float(np.sum(ll))
        except Exception:
            return HUGE

    def tedp_fixed_nll_joint(
        self, raw: np.ndarray, df: pd.DataFrame, form: str, estimate_d: bool
    ) -> float:
        try:
            rho = self.decode_rho(float(raw[0]))
            eta = self.positive_from_raw(float(raw[1]))
            lam = self.positive_from_raw(float(raw[2]))
            d = self.decode_d(float(raw[3]), form) if estimate_d else 1.0
            dy = df["increment"].values.astype(float)
            dL = self.delta_lambda(
                df["time"].values, df["previous_time"].values, d, form
            )
            ll = self.tedp_logpdf_increment(dy, dL, rho, eta, lam)
            if not np.all(np.isfinite(ll)):
                return HUGE
            return -float(np.sum(ll))
        except Exception:
            return HUGE

    def initial_fixed_raw_given_rho(
        self, df: pd.DataFrame, form: str, estimate_d: bool, rho: float
    ) -> np.ndarray:
        d0 = float(self.config["d_init"]) if estimate_d else 1.0
        if estimate_d:
            bounds = (
                self.config["d_bounds_power"]
                if form == "power"
                else self.config["d_bounds_exp"]
            )
            d0 = float(np.clip(d0, bounds[0], bounds[1]))
        eta0, lam0 = self.initial_eta_lambda(df, form, d0, rho)
        if estimate_d:
            return np.array(
                [
                    self.raw_from_positive(eta0),
                    self.raw_from_positive(lam0),
                    self.encode_d(d0, form),
                ],
                dtype=float,
            )
        return np.array(
            [self.raw_from_positive(eta0), self.raw_from_positive(lam0)], dtype=float
        )

    def estimate_fixed_for_given_rho(
        self, df: pd.DataFrame, form: str, estimate_d: bool, rho: float
    ) -> Dict[str, Any]:
        x0 = self.initial_fixed_raw_given_rho(df, form, estimate_d, rho)
        xhat, nll, success, msg, nit, nfev = self.optimize_with_restarts(
            self.tedp_fixed_nll_given_rho,
            x0,
            (df, form, estimate_d, rho),
            seed=int(2028 + int(1000 * rho)),
        )
        eta = self.positive_from_raw(float(xhat[0]))
        lam = self.positive_from_raw(float(xhat[1]))
        d = self.decode_d(float(xhat[2]), form) if estimate_d else 1.0
        loglik = -float(nll)
        n = len(df)
        k = 3 if estimate_d else 2
        aic, bic, aicc = self.info_criteria(loglik, k, n)
        return {
            "rho": float(rho),
            "eta": eta,
            "lambda": lam,
            "d": d,
            "loglik": loglik,
            "k": k,
            "n": n,
            "AIC": aic,
            "BIC": bic,
            "AICc": aicc,
            "converged": bool(success and np.isfinite(loglik)),
            "message": msg,
            "nit": nit,
            "nfev": nfev,
            "x_raw": xhat.tolist(),
        }

    def profile_rho_fixed_effect(
        self, df: pd.DataFrame, form: str, estimate_d: bool
    ) -> pd.DataFrame:
        rho_grid = self.config["rho_estimation"]["rho_grid"]
        rows = []
        for rho in rho_grid:
            rho = float(rho)
            rlo, rhi = self.config["rho_bounds"]
            if not rlo < rho < rhi:
                continue
            row = self.estimate_fixed_for_given_rho(df, form, estimate_d, rho)
            rows.append(row)
        if not rows:
            raise RuntimeError("rho_grid has no valid values within rho_bounds.")
        return (
            pd.DataFrame(rows)
            .sort_values(self.config["selection_criterion"], ascending=True)
            .reset_index(drop=True)
        )

    def joint_refine_from_profile(
        self,
        df: pd.DataFrame,
        form: str,
        estimate_d: bool,
        best_profile: Dict[str, Any],
    ) -> Dict[str, Any]:
        rho0 = float(best_profile["rho"])
        eta0 = float(best_profile["eta"])
        lam0 = float(best_profile["lambda"])
        d0 = float(best_profile["d"])
        if estimate_d:
            x0 = np.array(
                [
                    self.encode_rho(rho0),
                    self.raw_from_positive(eta0),
                    self.raw_from_positive(lam0),
                    self.encode_d(d0, form),
                ],
                dtype=float,
            )
        else:
            x0 = np.array(
                [
                    self.encode_rho(rho0),
                    self.raw_from_positive(eta0),
                    self.raw_from_positive(lam0),
                ],
                dtype=float,
            )
        xhat, nll, success, msg, nit, nfev = self.optimize_with_restarts(
            self.tedp_fixed_nll_joint, x0, (df, form, estimate_d), seed=3028
        )
        rho = self.decode_rho(float(xhat[0]))
        eta = self.positive_from_raw(float(xhat[1]))
        lam = self.positive_from_raw(float(xhat[2]))
        d = self.decode_d(float(xhat[3]), form) if estimate_d else 1.0
        loglik = -float(nll)
        n = len(df)
        k = 4 if estimate_d else 3
        aic, bic, aicc = self.info_criteria(loglik, k, n)
        return {
            "rho": rho,
            "eta": eta,
            "lambda": lam,
            "d": d,
            "loglik": loglik,
            "k": k,
            "n": n,
            "AIC": aic,
            "BIC": bic,
            "AICc": aicc,
            "converged": bool(success and np.isfinite(loglik)),
            "message": msg,
            "nit": nit,
            "nfev": nfev,
            "profile_rho_start": rho0,
            "profile_loglik_start": float(best_profile["loglik"]),
            "x_raw": xhat.tolist(),
        }

    def estimate_tedp_fixed(
        self, df: pd.DataFrame, form: str, estimate_d: bool, case_name: str
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        profile_df = self.profile_rho_fixed_effect(df, form, estimate_d)
        best_profile = profile_df.iloc[0].to_dict()
        if self.config["rho_estimation"].get("joint_refine_after_profile", True):
            best = self.joint_refine_from_profile(df, form, estimate_d, best_profile)
            refinement_used = True
        else:
            best = dict(best_profile)
            best["k"] = int(best["k"]) + 1
            best["AIC"], best["BIC"], best["AICc"] = self.info_criteria(
                best["loglik"], best["k"], best["n"]
            )
            refinement_used = False
        result = {
            "case": case_name,
            "model": "TEDP",
            "time_form": form,
            "random_effect_location": "none",
            "random_effect_dist_eta": "",
            "random_effect_dist_lambda": "",
            "converged": bool(best["converged"]),
            "loglik": float(best["loglik"]),
            "k": int(best["k"]),
            "n": int(best["n"]),
            "AIC": float(best["AIC"]),
            "BIC": float(best["BIC"]),
            "AICc": float(best["AICc"]),
            "rho": float(best["rho"]),
            "eta": float(best["eta"]),
            "lambda": float(best["lambda"]),
            "d": float(best["d"]),
            "cv_eta": np.nan,
            "cv_lambda": np.nan,
            "details_json": json.dumps(
                {
                    "rho_strategy": self.config["rho_estimation"]["strategy"],
                    "refinement_used": refinement_used,
                    "best_profile_rho": float(best_profile["rho"]),
                    "best_profile_loglik": float(best_profile["loglik"]),
                    "message": best.get("message", ""),
                    "nit": int(best.get("nit", -1)),
                    "nfev": int(best.get("nfev", -1)),
                },
                ensure_ascii=False,
            ),
        }
        profile_df = profile_df.copy()
        profile_df.insert(0, "case", case_name)
        profile_df.insert(1, "time_form", form)
        profile_df.insert(2, "estimate_d", bool(estimate_d))
        return (result, profile_df)

    def estimate_tedp_linear_fixed(
        self, df: pd.DataFrame
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        return self.estimate_tedp_fixed(
            df, form="linear", estimate_d=False, case_name="linear_fixed"
        )

    def estimate_tedp_nonlinear_fixed_for_form(
        self, df: pd.DataFrame, form: str
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        return self.estimate_tedp_fixed(
            df, form=form, estimate_d=True, case_name="nonlinear_fixed"
        )

    def em_eta_e_step(
        self,
        groups: List[Dict[str, np.ndarray]],
        form: str,
        rho: float,
        eta_mean: float,
        lam: float,
        cv_eta: float,
        d: float,
        dist_eta: str,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, float]:
        nodes, q_weights = self.quadrature_nodes(
            dist_eta,
            eta_mean,
            cv_eta,
            self.config["quadrature_nodes_1d"],
            positive=True,
        )
        log_qw = np.log(q_weights + TINY)
        post_weights = []
        total_loglik = 0.0
        for g in groups:
            dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
            dy = g["dy"]
            ll_nodes = []
            for node in nodes:
                ll_nodes.append(self.tedp_unit_loglik(dy, dL, rho, float(node), lam))
            log_joint = np.asarray(ll_nodes) + log_qw
            lse = logsumexp(log_joint)
            w = np.exp(log_joint - lse)
            post_weights.append(w)
            total_loglik += float(lse)
        return (post_weights, nodes, q_weights, total_loglik)

    def posterior_mean_cv_1d(
        self, weights: List[np.ndarray], nodes: np.ndarray
    ) -> Tuple[float, float]:
        all_w = np.concatenate(weights)
        all_x = np.tile(nodes, len(weights))
        all_w = all_w / max(np.sum(all_w), TINY)
        mean = max(float(np.sum(all_w * all_x)), TINY)
        var = float(np.sum(all_w * (all_x - mean) ** 2))
        cv = math.sqrt(max(var, TINY)) / mean
        return (mean, cv)

    def em_eta_m_step(
        self,
        groups: List[Dict[str, np.ndarray]],
        weights: List[np.ndarray],
        nodes: np.ndarray,
        form: str,
        rho_fixed: float,
        lam_old: float,
        d_old: float,
    ) -> Tuple[float, float]:

        def q_nll(z: np.ndarray) -> float:
            try:
                lam = self.positive_from_raw(float(z[0]))
                d = self.decode_d(float(z[1]), form)
                q = 0.0
                for g, w in zip(groups, weights):
                    dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
                    dy = g["dy"]
                    for node, wij in zip(nodes, w):
                        q += float(wij) * self.tedp_unit_loglik(
                            dy, dL, rho_fixed, float(node), lam
                        )
                if not np.isfinite(q):
                    return HUGE
                return -q
            except Exception:
                return HUGE

        x0 = np.array(
            [self.raw_from_positive(lam_old), self.encode_d(d_old, form)], dtype=float
        )
        res = minimize(
            q_nll,
            x0,
            method=self.config["optimizer_method"],
            options={
                "maxiter": self.config["maxiter"],
                "ftol": self.config["ftol"],
                "gtol": self.config["gtol"],
            },
        )
        z = res.x if res.x is not None else x0
        return (self.positive_from_raw(float(z[0])), self.decode_d(float(z[1]), form))

    def estimate_tedp_re_eta(
        self,
        df: pd.DataFrame,
        groups: List[Dict[str, np.ndarray]],
        selected_form: str,
        fixed_best: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        dist_eta = self.config["random_effects"]["eta"]["dist"]
        rho = float(fixed_best["rho"])
        eta_mean = max(float(fixed_best["eta"]), self.config["min_eta"])
        lam = max(float(fixed_best["lambda"]), self.config["min_lambda"])
        d = float(fixed_best["d"])
        cv_eta = float(self.config["random_effects"]["eta"]["cv_init"])
        history = []
        prev_ll = -np.inf
        converged = False
        for it in range(1, int(self.config["em_max_iter"]) + 1):
            weights, nodes, _, _ = self.em_eta_e_step(
                groups, selected_form, rho, eta_mean, lam, cv_eta, d, dist_eta
            )
            eta_mean_new, cv_eta_new = self.posterior_mean_cv_1d(weights, nodes)
            lo, hi = self.config["random_effects"]["eta"]["cv_bounds"]
            cv_eta_new = float(np.clip(cv_eta_new, lo, hi))
            lam_new, d_new = self.em_eta_m_step(
                groups, weights, nodes, selected_form, rho, lam, d
            )
            _, _, _, new_ll = self.em_eta_e_step(
                groups,
                selected_form,
                rho,
                eta_mean_new,
                lam_new,
                cv_eta_new,
                d_new,
                dist_eta,
            )
            diff = new_ll - prev_ll if np.isfinite(prev_ll) else np.inf
            history.append(
                {
                    "case": "nonlinear_RE_eta",
                    "iter": it,
                    "loglik": new_ll,
                    "rho": rho,
                    "eta": eta_mean_new,
                    "lambda": lam_new,
                    "d": d_new,
                    "cv_eta": cv_eta_new,
                    "cv_lambda": np.nan,
                    "delta_loglik": diff,
                }
            )
            eta_mean, lam, cv_eta, d = (eta_mean_new, lam_new, cv_eta_new, d_new)
            if it > 2 and abs(diff) < float(self.config["em_tol"]):
                converged = True
                break
            prev_ll = new_ll
        loglik = float(history[-1]["loglik"])
        n = len(df)
        k = 4
        aic, bic, aicc = self.info_criteria(loglik, k, n)
        result = {
            "case": "nonlinear_RE_eta",
            "model": "TEDP",
            "time_form": selected_form,
            "random_effect_location": "eta",
            "random_effect_dist_eta": dist_eta,
            "random_effect_dist_lambda": "",
            "converged": converged,
            "loglik": loglik,
            "k": k,
            "n": n,
            "AIC": aic,
            "BIC": bic,
            "AICc": aicc,
            "rho": rho,
            "eta": eta_mean,
            "lambda": lam,
            "d": d,
            "cv_eta": cv_eta,
            "cv_lambda": np.nan,
            "details_json": json.dumps(
                {"em_iter": len(history), "em_tol": self.config["em_tol"]},
                ensure_ascii=False,
            ),
        }
        return (result, pd.DataFrame(history))

    def em_lambda_e_step(
        self,
        groups: List[Dict[str, np.ndarray]],
        form: str,
        rho: float,
        eta: float,
        lam_mean: float,
        cv_lam: float,
        d: float,
        dist_lam: str,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, float]:
        nodes, q_weights = self.quadrature_nodes(
            dist_lam,
            lam_mean,
            cv_lam,
            self.config["quadrature_nodes_1d"],
            positive=True,
        )
        nodes = np.maximum(nodes, self.config["min_lambda"])
        log_qw = np.log(q_weights + TINY)
        post_weights = []
        total_loglik = 0.0
        for g in groups:
            dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
            dy = g["dy"]
            ll_nodes = []
            for node in nodes:
                ll_nodes.append(self.tedp_unit_loglik(dy, dL, rho, eta, float(node)))
            log_joint = np.asarray(ll_nodes) + log_qw
            lse = logsumexp(log_joint)
            w = np.exp(log_joint - lse)
            post_weights.append(w)
            total_loglik += float(lse)
        return (post_weights, nodes, q_weights, total_loglik)

    def em_lambda_m_step(
        self,
        groups: List[Dict[str, np.ndarray]],
        weights: List[np.ndarray],
        lam_nodes: np.ndarray,
        form: str,
        rho_fixed: float,
        eta_old: float,
        d_old: float,
    ) -> Tuple[float, float]:

        def q_nll(z: np.ndarray) -> float:
            try:
                eta = self.positive_from_raw(float(z[0]))
                d = self.decode_d(float(z[1]), form)
                q = 0.0
                for g, w in zip(groups, weights):
                    dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
                    dy = g["dy"]
                    for node, wij in zip(lam_nodes, w):
                        q += float(wij) * self.tedp_unit_loglik(
                            dy, dL, rho_fixed, eta, float(node)
                        )
                if not np.isfinite(q):
                    return HUGE
                return -q
            except Exception:
                return HUGE

        x0 = np.array(
            [self.raw_from_positive(eta_old), self.encode_d(d_old, form)], dtype=float
        )
        res = minimize(
            q_nll,
            x0,
            method=self.config["optimizer_method"],
            options={
                "maxiter": self.config["maxiter"],
                "ftol": self.config["ftol"],
                "gtol": self.config["gtol"],
            },
        )
        z = res.x if res.x is not None else x0
        return (self.positive_from_raw(float(z[0])), self.decode_d(float(z[1]), form))

    def estimate_tedp_re_lambda(
        self,
        df: pd.DataFrame,
        groups: List[Dict[str, np.ndarray]],
        selected_form: str,
        fixed_best: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        dist_lam = self.config["random_effects"]["lambda"]["dist"]
        rho = float(fixed_best["rho"])
        eta = max(float(fixed_best["eta"]), self.config["min_eta"])
        lam_mean = max(float(fixed_best["lambda"]), self.config["min_lambda"])
        d = float(fixed_best["d"])
        cv_lam = float(self.config["random_effects"]["lambda"]["cv_init"])
        history = []
        prev_ll = -np.inf
        converged = False
        for it in range(1, int(self.config["em_max_iter"]) + 1):
            weights, nodes, _, _ = self.em_lambda_e_step(
                groups, selected_form, rho, eta, lam_mean, cv_lam, d, dist_lam
            )
            lam_mean_new, cv_lam_new = self.posterior_mean_cv_1d(weights, nodes)
            lo, hi = self.config["random_effects"]["lambda"]["cv_bounds"]
            cv_lam_new = float(np.clip(cv_lam_new, lo, hi))
            eta_new, d_new = self.em_lambda_m_step(
                groups, weights, nodes, selected_form, rho, eta, d
            )
            _, _, _, new_ll = self.em_lambda_e_step(
                groups,
                selected_form,
                rho,
                eta_new,
                lam_mean_new,
                cv_lam_new,
                d_new,
                dist_lam,
            )
            diff = new_ll - prev_ll if np.isfinite(prev_ll) else np.inf
            history.append(
                {
                    "case": "nonlinear_RE_lambda",
                    "iter": it,
                    "loglik": new_ll,
                    "rho": rho,
                    "eta": eta_new,
                    "lambda": lam_mean_new,
                    "d": d_new,
                    "cv_eta": np.nan,
                    "cv_lambda": cv_lam_new,
                    "delta_loglik": diff,
                }
            )
            eta, lam_mean, cv_lam, d = (eta_new, lam_mean_new, cv_lam_new, d_new)
            if it > 2 and abs(diff) < float(self.config["em_tol"]):
                converged = True
                break
            prev_ll = new_ll
        loglik = float(history[-1]["loglik"])
        n = len(df)
        k = 4
        aic, bic, aicc = self.info_criteria(loglik, k, n)
        result = {
            "case": "nonlinear_RE_lambda",
            "model": "TEDP",
            "time_form": selected_form,
            "random_effect_location": "lambda",
            "random_effect_dist_eta": "",
            "random_effect_dist_lambda": dist_lam,
            "converged": converged,
            "loglik": loglik,
            "k": k,
            "n": n,
            "AIC": aic,
            "BIC": bic,
            "AICc": aicc,
            "rho": rho,
            "eta": eta,
            "lambda": lam_mean,
            "d": d,
            "cv_eta": np.nan,
            "cv_lambda": cv_lam,
            "details_json": json.dumps(
                {"em_iter": len(history), "em_tol": self.config["em_tol"]},
                ensure_ascii=False,
            ),
        }
        return (result, pd.DataFrame(history))

    def em_both_e_step(
        self,
        groups: List[Dict[str, np.ndarray]],
        form: str,
        rho: float,
        eta_mean: float,
        lam_mean: float,
        cv_eta: float,
        cv_lam: float,
        d: float,
        dist_eta: str,
        dist_lam: str,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        eta_nodes, eta_w = self.quadrature_nodes(
            dist_eta,
            eta_mean,
            cv_eta,
            self.config["quadrature_nodes_2d"],
            positive=True,
        )
        lam_nodes, lam_w = self.quadrature_nodes(
            dist_lam,
            lam_mean,
            cv_lam,
            self.config["quadrature_nodes_2d"],
            positive=True,
        )
        eta_nodes = np.maximum(eta_nodes, self.config["min_eta"])
        lam_nodes = np.maximum(lam_nodes, self.config["min_lambda"])
        E, L = np.meshgrid(eta_nodes, lam_nodes, indexing="ij")
        W0 = np.outer(eta_w, lam_w)
        log_W0 = np.log(W0 + TINY)
        post_weights = []
        total_loglik = 0.0
        for g in groups:
            dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
            dy = g["dy"]
            log_joint = np.empty_like(E, dtype=float)
            for a in range(E.shape[0]):
                for b in range(E.shape[1]):
                    log_joint[a, b] = (
                        self.tedp_unit_loglik(
                            dy, dL, rho, float(E[a, b]), float(L[a, b])
                        )
                        + log_W0[a, b]
                    )
            lse = logsumexp(log_joint.ravel())
            w = np.exp(log_joint - lse)
            post_weights.append(w)
            total_loglik += float(lse)
        return (post_weights, eta_nodes, lam_nodes, eta_w, lam_w, total_loglik)

    def posterior_mean_cv_both(
        self, weights_2d: List[np.ndarray], eta_nodes: np.ndarray, lam_nodes: np.ndarray
    ) -> Tuple[float, float, float, float]:
        E, L = np.meshgrid(eta_nodes, lam_nodes, indexing="ij")
        sum_w = 0.0
        mean_eta = 0.0
        mean_lam = 0.0
        for W in weights_2d:
            sum_w += float(np.sum(W))
            mean_eta += float(np.sum(W * E))
            mean_lam += float(np.sum(W * L))
        sum_w = max(sum_w, TINY)
        mean_eta = max(mean_eta / sum_w, self.config["min_eta"])
        mean_lam = max(mean_lam / sum_w, self.config["min_lambda"])
        var_eta = 0.0
        var_lam = 0.0
        for W in weights_2d:
            var_eta += float(np.sum(W * (E - mean_eta) ** 2))
            var_lam += float(np.sum(W * (L - mean_lam) ** 2))
        var_eta /= sum_w
        var_lam /= sum_w
        cv_eta = math.sqrt(max(var_eta, TINY)) / mean_eta
        cv_lam = math.sqrt(max(var_lam, TINY)) / mean_lam
        lo_e, hi_e = self.config["random_effects"]["eta"]["cv_bounds"]
        lo_l, hi_l = self.config["random_effects"]["lambda"]["cv_bounds"]
        cv_eta = float(np.clip(cv_eta, lo_e, hi_e))
        cv_lam = float(np.clip(cv_lam, lo_l, hi_l))
        return (mean_eta, mean_lam, cv_eta, cv_lam)

    def em_both_m_step_d(
        self,
        groups: List[Dict[str, np.ndarray]],
        weights_2d: List[np.ndarray],
        eta_nodes: np.ndarray,
        lam_nodes: np.ndarray,
        form: str,
        rho_fixed: float,
        d_old: float,
    ) -> float:
        E, L = np.meshgrid(eta_nodes, lam_nodes, indexing="ij")

        def q_nll(z: np.ndarray) -> float:
            try:
                d = self.decode_d(float(z[0]), form)
                q = 0.0
                for g, W in zip(groups, weights_2d):
                    dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
                    dy = g["dy"]
                    for a in range(E.shape[0]):
                        for b in range(E.shape[1]):
                            q += float(W[a, b]) * self.tedp_unit_loglik(
                                dy, dL, rho_fixed, float(E[a, b]), float(L[a, b])
                            )
                if not np.isfinite(q):
                    return HUGE
                return -q
            except Exception:
                return HUGE

        x0 = np.array([self.encode_d(d_old, form)], dtype=float)
        res = minimize(
            q_nll,
            x0,
            method=self.config["optimizer_method"],
            options={
                "maxiter": self.config["maxiter"],
                "ftol": self.config["ftol"],
                "gtol": self.config["gtol"],
            },
        )
        z = res.x if res.x is not None else x0
        return self.decode_d(float(z[0]), form)

    def estimate_tedp_re_both(
        self,
        df: pd.DataFrame,
        groups: List[Dict[str, np.ndarray]],
        selected_form: str,
        fixed_best: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        dist_eta = self.config["random_effects"]["eta"]["dist"]
        dist_lam = self.config["random_effects"]["lambda"]["dist"]
        rho = float(fixed_best["rho"])
        eta_mean = max(float(fixed_best["eta"]), self.config["min_eta"])
        lam_mean = max(float(fixed_best["lambda"]), self.config["min_lambda"])
        d = float(fixed_best["d"])
        cv_eta = float(self.config["random_effects"]["eta"]["cv_init"])
        cv_lam = float(self.config["random_effects"]["lambda"]["cv_init"])
        history = []
        prev_ll = -np.inf
        converged = False
        for it in range(1, int(self.config["em_max_iter"]) + 1):
            weights_2d, eta_nodes, lam_nodes, _, _, _ = self.em_both_e_step(
                groups,
                selected_form,
                rho,
                eta_mean,
                lam_mean,
                cv_eta,
                cv_lam,
                d,
                dist_eta,
                dist_lam,
            )
            eta_new, lam_new, cv_eta_new, cv_lam_new = self.posterior_mean_cv_both(
                weights_2d, eta_nodes, lam_nodes
            )
            d_new = self.em_both_m_step_d(
                groups, weights_2d, eta_nodes, lam_nodes, selected_form, rho, d
            )
            _, _, _, _, _, new_ll = self.em_both_e_step(
                groups,
                selected_form,
                rho,
                eta_new,
                lam_new,
                cv_eta_new,
                cv_lam_new,
                d_new,
                dist_eta,
                dist_lam,
            )
            diff = new_ll - prev_ll if np.isfinite(prev_ll) else np.inf
            history.append(
                {
                    "case": "nonlinear_RE_both",
                    "iter": it,
                    "loglik": new_ll,
                    "rho": rho,
                    "eta": eta_new,
                    "lambda": lam_new,
                    "d": d_new,
                    "cv_eta": cv_eta_new,
                    "cv_lambda": cv_lam_new,
                    "delta_loglik": diff,
                }
            )
            eta_mean, lam_mean, cv_eta, cv_lam, d = (
                eta_new,
                lam_new,
                cv_eta_new,
                cv_lam_new,
                d_new,
            )
            if it > 2 and abs(diff) < float(self.config["em_tol"]):
                converged = True
                break
            prev_ll = new_ll
        loglik = float(history[-1]["loglik"])
        n = len(df)
        k = 5
        aic, bic, aicc = self.info_criteria(loglik, k, n)
        result = {
            "case": "nonlinear_RE_both",
            "model": "TEDP",
            "time_form": selected_form,
            "random_effect_location": "both",
            "random_effect_dist_eta": dist_eta,
            "random_effect_dist_lambda": dist_lam,
            "converged": converged,
            "loglik": loglik,
            "k": k,
            "n": n,
            "AIC": aic,
            "BIC": bic,
            "AICc": aicc,
            "rho": rho,
            "eta": eta_mean,
            "lambda": lam_mean,
            "d": d,
            "cv_eta": cv_eta,
            "cv_lambda": cv_lam,
            "details_json": json.dumps(
                {"em_iter": len(history), "em_tol": self.config["em_tol"]},
                ensure_ascii=False,
            ),
        }
        return (result, pd.DataFrame(history))
