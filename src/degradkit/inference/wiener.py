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


class WienerEngine(NumericalEngine):

    def __init__(self, config):
        self.config = config

    def wp_logpdf_increment(
        self,
        dy: np.ndarray,
        dL: np.ndarray,
        eta: float | np.ndarray,
        lam: float | np.ndarray,
    ) -> np.ndarray:
        dy = np.asarray(dy, dtype=float)
        dL = np.asarray(dL, dtype=float)
        eta = np.asarray(eta, dtype=float)
        lam = np.asarray(lam, dtype=float)
        lam = np.maximum(lam, self.config["min_lambda"])
        dL = np.maximum(dL, TINY)
        return (
            0.5 * (np.log(lam) - np.log(2.0 * np.pi * dL))
            - 0.5 * lam * (dy - eta * dL) ** 2 / dL
        )

    def wp_unit_loglik(
        self, dy: np.ndarray, dL: np.ndarray, eta: float, lam: float
    ) -> float:
        ll = self.wp_logpdf_increment(dy, dL, eta, lam)
        if not np.all(np.isfinite(ll)):
            return -HUGE
        return float(np.sum(ll))

    def closed_form_wp_given_d(
        self, df: pd.DataFrame, form: str, d: float
    ) -> Dict[str, float]:
        dy = df["increment"].values.astype(float)
        t = df["time"].values.astype(float)
        t_prev = df["previous_time"].values.astype(float)
        dL = self.delta_lambda(t, t_prev, d, form)
        eta = float(np.sum(dy) / np.sum(dL))
        rss_scaled = float(np.sum((dy - eta * dL) ** 2 / dL))
        n = len(dy)
        lam = float(n / max(rss_scaled, TINY))
        loglik = float(np.sum(self.wp_logpdf_increment(dy, dL, eta, lam)))
        return {"eta": eta, "lambda": lam, "d": float(d), "loglik": loglik}

    def estimate_wp_linear_fixed(self, df: pd.DataFrame) -> Dict[str, Any]:
        pars = self.closed_form_wp_given_d(df, "linear", 1.0)
        n = len(df)
        k = 2
        aic, bic, aicc = self.info_criteria(pars["loglik"], k, n)
        return {
            "case": "linear_fixed",
            "model": "WP",
            "time_form": "linear",
            "random_effect_location": "none",
            "random_effect_dist_eta": "",
            "random_effect_dist_lambda": "",
            "converged": True,
            "loglik": pars["loglik"],
            "k": k,
            "n": n,
            "AIC": aic,
            "BIC": bic,
            "AICc": aicc,
            "eta": pars["eta"],
            "lambda": pars["lambda"],
            "d": 1.0,
            "cv_eta": np.nan,
            "cv_lambda": np.nan,
            "details_json": json.dumps({"closed_form": True}, ensure_ascii=False),
        }

    def nonlinear_fixed_nll(
        self, raw: np.ndarray, df: pd.DataFrame, form: str
    ) -> float:
        try:
            eta = float(raw[0])
            lam = self.positive_from_raw(float(raw[1]))
            d = self.decode_d(float(raw[2]), form)
            dy = df["increment"].values.astype(float)
            dL = self.delta_lambda(
                df["time"].values, df["previous_time"].values, d, form
            )
            ll = self.wp_logpdf_increment(dy, dL, eta, lam)
            if not np.all(np.isfinite(ll)):
                return HUGE
            return -float(np.sum(ll))
        except Exception:
            return HUGE

    def init_nonlinear_fixed(self, df: pd.DataFrame, form: str) -> np.ndarray:
        d0 = float(self.config["d_init"])
        d0 = float(
            np.clip(
                d0,
                *(
                    self.config["d_bounds_power"]
                    if form == "power"
                    else self.config["d_bounds_exp"]
                ),
            )
        )
        pars = self.closed_form_wp_given_d(df, form, d0)
        return np.array(
            [
                pars["eta"],
                self.raw_from_positive(pars["lambda"]),
                self.encode_d(d0, form),
            ],
            dtype=float,
        )

    def estimate_wp_nonlinear_fixed_for_form(
        self, df: pd.DataFrame, form: str
    ) -> Dict[str, Any]:
        x0 = self.init_nonlinear_fixed(df, form)
        xhat, nll, success, msg, nit, nfev = self.optimize_with_restarts(
            self.nonlinear_fixed_nll, x0, (df, form)
        )
        eta = float(xhat[0])
        lam = self.positive_from_raw(float(xhat[1]))
        d = self.decode_d(float(xhat[2]), form)
        loglik = -float(nll)
        n = len(df)
        k = 3
        aic, bic, aicc = self.info_criteria(loglik, k, n)
        return {
            "case": "nonlinear_fixed",
            "model": "WP",
            "time_form": form,
            "random_effect_location": "none",
            "random_effect_dist_eta": "",
            "random_effect_dist_lambda": "",
            "converged": bool(success and np.isfinite(loglik)),
            "loglik": loglik,
            "k": k,
            "n": n,
            "AIC": aic,
            "BIC": bic,
            "AICc": aicc,
            "eta": eta,
            "lambda": lam,
            "d": d,
            "cv_eta": np.nan,
            "cv_lambda": np.nan,
            "details_json": json.dumps(
                {"message": msg, "nit": nit, "nfev": nfev}, ensure_ascii=False
            ),
        }

    def em_eta_e_step(
        self,
        groups: List[Dict[str, np.ndarray]],
        form: str,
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
            positive=False,
        )
        log_qw = np.log(q_weights + TINY)
        post_weights = []
        total_loglik = 0.0
        for g in groups:
            dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
            dy = g["dy"]
            ll_nodes = []
            for node in nodes:
                ll_nodes.append(self.wp_unit_loglik(dy, dL, float(node), lam))
            log_joint = np.asarray(ll_nodes) + log_qw
            lse = logsumexp(log_joint)
            w = np.exp(log_joint - lse)
            post_weights.append(w)
            total_loglik += float(lse)
        return (post_weights, nodes, q_weights, total_loglik)

    def em_eta_m_step(
        self,
        groups: List[Dict[str, np.ndarray]],
        weights: List[np.ndarray],
        nodes: np.ndarray,
        form: str,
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
                        q += float(wij) * self.wp_unit_loglik(dy, dL, float(node), lam)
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

    def posterior_mean_cv_1d(
        self, weights: List[np.ndarray], nodes: np.ndarray, positive: bool = False
    ) -> Tuple[float, float]:
        all_w = np.concatenate(weights)
        all_x = np.tile(nodes, len(weights))
        all_w = all_w / max(np.sum(all_w), TINY)
        mean = float(np.sum(all_w * all_x))
        var = float(np.sum(all_w * (all_x - mean) ** 2))
        if positive:
            mean = max(mean, TINY)
            cv = math.sqrt(max(var, TINY)) / mean
        else:
            denom = max(abs(mean), 1.0 if abs(mean) < TINY else abs(mean))
            cv = math.sqrt(max(var, TINY)) / denom
        cv = float(
            np.clip(
                cv,
                self.config["random_effects"]["eta"]["cv_bounds"][0],
                self.config["random_effects"]["eta"]["cv_bounds"][1],
            )
        )
        return (mean, cv)

    def estimate_wp_re_eta(
        self,
        df: pd.DataFrame,
        groups: List[Dict[str, np.ndarray]],
        selected_form: str,
        fixed_best: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        dist_eta = self.config["random_effects"]["eta"]["dist"]
        eta_mean = float(fixed_best["eta"])
        lam = float(fixed_best["lambda"])
        d = float(fixed_best["d"])
        cv_eta = float(self.config["random_effects"]["eta"]["cv_init"])
        history = []
        prev_ll = -np.inf
        converged = False
        for it in range(1, int(self.config["em_max_iter"]) + 1):
            weights, nodes, _, marginal_ll = self.em_eta_e_step(
                groups, selected_form, eta_mean, lam, cv_eta, d, dist_eta
            )
            eta_mean_new, cv_eta_new = self.posterior_mean_cv_1d(
                weights, nodes, positive=False
            )
            lam_new, d_new = self.em_eta_m_step(
                groups, weights, nodes, selected_form, lam, d
            )
            _, _, _, new_ll = self.em_eta_e_step(
                groups,
                selected_form,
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
            "model": "WP",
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
                ll_nodes.append(self.wp_unit_loglik(dy, dL, eta, float(node)))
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
        eta_old: float,
        d_old: float,
    ) -> Tuple[float, float]:

        def q_nll(z: np.ndarray) -> float:
            try:
                eta = float(z[0])
                d = self.decode_d(float(z[1]), form)
                q = 0.0
                for g, w in zip(groups, weights):
                    dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
                    dy = g["dy"]
                    for node, wij in zip(lam_nodes, w):
                        q += float(wij) * self.wp_unit_loglik(dy, dL, eta, float(node))
                if not np.isfinite(q):
                    return HUGE
                return -q
            except Exception:
                return HUGE

        x0 = np.array([eta_old, self.encode_d(d_old, form)], dtype=float)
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
        return (float(z[0]), self.decode_d(float(z[1]), form))

    def posterior_mean_cv_lambda(
        self, weights: List[np.ndarray], nodes: np.ndarray
    ) -> Tuple[float, float]:
        all_w = np.concatenate(weights)
        all_x = np.tile(nodes, len(weights))
        all_w = all_w / max(np.sum(all_w), TINY)
        mean = max(float(np.sum(all_w * all_x)), self.config["min_lambda"])
        var = float(np.sum(all_w * (all_x - mean) ** 2))
        cv = math.sqrt(max(var, TINY)) / mean
        lo, hi = self.config["random_effects"]["lambda"]["cv_bounds"]
        cv = float(np.clip(cv, lo, hi))
        return (mean, cv)

    def estimate_wp_re_lambda(
        self,
        df: pd.DataFrame,
        groups: List[Dict[str, np.ndarray]],
        selected_form: str,
        fixed_best: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        dist_lam = self.config["random_effects"]["lambda"]["dist"]
        eta = float(fixed_best["eta"])
        lam_mean = float(fixed_best["lambda"])
        d = float(fixed_best["d"])
        cv_lam = float(self.config["random_effects"]["lambda"]["cv_init"])
        history = []
        prev_ll = -np.inf
        converged = False
        for it in range(1, int(self.config["em_max_iter"]) + 1):
            weights, nodes, _, marginal_ll = self.em_lambda_e_step(
                groups, selected_form, eta, lam_mean, cv_lam, d, dist_lam
            )
            lam_mean_new, cv_lam_new = self.posterior_mean_cv_lambda(weights, nodes)
            eta_new, d_new = self.em_lambda_m_step(
                groups, weights, nodes, selected_form, eta, d
            )
            _, _, _, new_ll = self.em_lambda_e_step(
                groups,
                selected_form,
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
            "model": "WP",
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
            positive=False,
        )
        lam_nodes, lam_w = self.quadrature_nodes(
            dist_lam,
            lam_mean,
            cv_lam,
            self.config["quadrature_nodes_2d"],
            positive=True,
        )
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
                        self.wp_unit_loglik(dy, dL, float(E[a, b]), float(L[a, b]))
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
        mean_eta /= sum_w
        mean_lam = max(mean_lam / sum_w, self.config["min_lambda"])
        var_eta = 0.0
        var_lam = 0.0
        for W in weights_2d:
            var_eta += float(np.sum(W * (E - mean_eta) ** 2))
            var_lam += float(np.sum(W * (L - mean_lam) ** 2))
        var_eta /= sum_w
        var_lam /= sum_w
        denom_eta = max(abs(mean_eta), 1.0 if abs(mean_eta) < TINY else abs(mean_eta))
        cv_eta = math.sqrt(max(var_eta, TINY)) / denom_eta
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
        d_old: float,
    ) -> float:
        E, L = np.meshgrid(eta_nodes, lam_nodes, indexing="ij")

        def q_nll(raw_d_arr: np.ndarray) -> float:
            try:
                raw_d = float(np.atleast_1d(raw_d_arr)[0])
                d = self.decode_d(raw_d, form)
                q = 0.0
                for g, W in zip(groups, weights_2d):
                    dL = self.delta_lambda(g["t"], g["previous_time"], d, form)
                    dy = g["dy"]
                    for a in range(E.shape[0]):
                        for b in range(E.shape[1]):
                            q += float(W[a, b]) * self.wp_unit_loglik(
                                dy, dL, float(E[a, b]), float(L[a, b])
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

    def estimate_wp_re_both(
        self,
        df: pd.DataFrame,
        groups: List[Dict[str, np.ndarray]],
        selected_form: str,
        fixed_best: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        dist_eta = self.config["random_effects"]["eta"]["dist"]
        dist_lam = self.config["random_effects"]["lambda"]["dist"]
        eta_mean = float(fixed_best["eta"])
        lam_mean = float(fixed_best["lambda"])
        d = float(fixed_best["d"])
        cv_eta = float(self.config["random_effects"]["eta"]["cv_init"])
        cv_lam = float(self.config["random_effects"]["lambda"]["cv_init"])
        history = []
        prev_ll = -np.inf
        converged = False
        for it in range(1, int(self.config["em_max_iter"]) + 1):
            weights_2d, eta_nodes, lam_nodes, _, _, marginal_ll = self.em_both_e_step(
                groups,
                selected_form,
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
                groups, weights_2d, eta_nodes, lam_nodes, selected_form, d
            )
            _, _, _, _, _, new_ll = self.em_both_e_step(
                groups,
                selected_form,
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
            "model": "WP",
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
