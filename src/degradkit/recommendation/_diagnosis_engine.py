"""Core diagnostic calculations extracted from the supplied research scripts."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Tuple
import time
import numpy as np
import pandas as pd

TINY = 1e-12
_DEFAULTS = {'tiny': 1e-12, 'monotone_tolerance': 1e-10, 'tail_quantiles': [0.9, 0.95, 0.99], 'outlier_iqr_factor': 1.5, 'negative_ratio_threshold_low': 0.01, 'negative_ratio_threshold_medium': 0.05, 'negative_magnitude_threshold_medium': 0.05, 'monotone_unit_ratio_high': 0.8, 'cv_low': 0.1, 'cv_medium': 0.25, 'cv_high': 0.5, 'nonlinear_precheck': {'enabled': True, 'power_d_grid': [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0, 2.05, 2.1, 2.15, 2.2, 2.25, 2.3, 2.35, 2.4, 2.45, 2.5, 2.55, 2.6, 2.65, 2.7, 2.75, 2.8, 2.85, 2.9, 2.95, 3.0], 'exp_d_grid': [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0, 2.05, 2.1, 2.15, 2.2, 2.25, 2.3, 2.35, 2.4, 2.45, 2.5, 2.55, 2.6, 2.65, 2.7, 2.75, 2.8, 2.85, 2.9, 2.95, 3.0], 'min_points': 5}}

class DataDiagnoser:

    def __init__(self):
        self.config = deepcopy(_DEFAULTS)

    def safe_float(self, x: Any, default: float=np.nan) -> float:
        try:
            y = float(x)
            if np.isfinite(y):
                return y
            return default
        except Exception:
            return default

    def safe_mean(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        return float(np.mean(x)) if len(x) else np.nan

    def safe_std(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        return float(np.std(x, ddof=1)) if len(x) > 1 else np.nan

    def safe_cv(self, x: np.ndarray) -> float:
        m = self.safe_mean(x)
        s = self.safe_std(x)
        if not np.isfinite(m) or abs(m) <= TINY or (not np.isfinite(s)):
            return np.nan
        return float(s / abs(m))

    def sample_skewness(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) < 3:
            return np.nan
        m = np.mean(x)
        sd = np.std(x, ddof=1)
        if sd <= TINY:
            return 0.0
        return float(np.mean(((x - m) / sd) ** 3))

    def sample_kurtosis_excess(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) < 4:
            return np.nan
        m = np.mean(x)
        sd = np.std(x, ddof=1)
        if sd <= TINY:
            return 0.0
        return float(np.mean(((x - m) / sd) ** 4) - 3.0)

    def iqr_outlier_ratio(self, x: np.ndarray, factor: float=1.5) -> float:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) < 4:
            return np.nan
        q1, q3 = np.quantile(x, [0.25, 0.75])
        iqr = q3 - q1
        if iqr <= TINY:
            return 0.0
        lo = q1 - factor * iqr
        hi = q3 + factor * iqr
        return float(np.mean((x < lo) | (x > hi)))

    def cv_level(self, cv: float, cfg: Dict[str, Any]=None) -> str:
        cfg = self.config if cfg is None else cfg
        if not np.isfinite(cv):
            return 'unknown'
        if cv < cfg['cv_low']:
            return 'low'
        if cv < cfg['cv_medium']:
            return 'moderate'
        if cv < cfg['cv_high']:
            return 'high'
        return 'very_high'

    def compute_unit_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        tol = float(self.config['monotone_tolerance'])
        for unit, g in df.groupby('unit', sort=False):
            g = g.sort_values('time').copy()
            x = g['degradation'].astype(float).to_numpy()
            t = g['time'].astype(float).to_numpy()
            inc = g.loc[~g['is_initial'], 'increment'].astype(float).to_numpy()
            dt = g.loc[~g['is_initial'], 'dt'].astype(float).to_numpy()
            inc_valid = inc[np.isfinite(inc)]
            dt_valid = dt[np.isfinite(dt)]
            x_valid = x[np.isfinite(x)]
            t_valid = t[np.isfinite(t)]
            n_obs = len(g)
            n_inc = len(inc_valid)
            negative_ratio = float(np.mean(inc_valid < -tol)) if n_inc else np.nan
            zero_ratio = float(np.mean(np.abs(inc_valid) <= tol)) if n_inc else np.nan
            positive_ratio = float(np.mean(inc_valid > tol)) if n_inc else np.nan
            negative_magnitude = np.sum(np.abs(inc_valid[inc_valid < -tol])) if n_inc else np.nan
            total_magnitude = np.sum(np.abs(inc_valid)) if n_inc else np.nan
            negative_magnitude_ratio = float(negative_magnitude / total_magnitude) if np.isfinite(total_magnitude) and total_magnitude > TINY else np.nan
            is_monotone = bool(np.all(inc_valid >= -tol)) if n_inc else False
            reversal_count = int(np.sum(inc_valid < -tol)) if n_inc else 0
            final_value = float(x_valid[-1]) if len(x_valid) else np.nan
            max_value = float(np.max(x_valid)) if len(x_valid) else np.nan
            min_value = float(np.min(x_valid)) if len(x_valid) else np.nan
            time_span = float(t_valid[-1] - t_valid[0]) if len(t_valid) >= 2 else np.nan
            avg_slope = float((x_valid[-1] - x_valid[0]) / time_span) if len(x_valid) >= 2 and np.isfinite(time_span) and (time_span > TINY) else np.nan
            if len(t_valid) >= 2 and np.std(t_valid) > TINY:
                try:
                    b, a = np.polyfit(t_valid, x_valid, 1)
                    ls_slope = float(b)
                except Exception:
                    ls_slope = np.nan
            else:
                ls_slope = np.nan
            rows.append({'unit': unit, 'n_obs': int(n_obs), 'n_increments': int(n_inc), 'time_start': float(t_valid[0]) if len(t_valid) else np.nan, 'time_end': float(t_valid[-1]) if len(t_valid) else np.nan, 'time_span': time_span, 'initial_degradation': float(x_valid[0]) if len(x_valid) else np.nan, 'final_degradation': final_value, 'min_degradation': min_value, 'max_degradation': max_value, 'mean_increment': self.safe_mean(inc_valid), 'std_increment': self.safe_std(inc_valid), 'cv_increment': self.safe_cv(inc_valid), 'negative_increment_ratio': negative_ratio, 'zero_increment_ratio': zero_ratio, 'positive_increment_ratio': positive_ratio, 'negative_magnitude_ratio': negative_magnitude_ratio, 'is_monotone': is_monotone, 'reversal_count': reversal_count, 'avg_slope': avg_slope, 'ls_slope': ls_slope})
        return pd.DataFrame(rows)

    def compute_panel_features(self, df: pd.DataFrame, unit_summary: pd.DataFrame, user_input: Dict[str, Any]) -> Dict[str, Any]:
        inc = df.loc[~df['is_initial'], 'increment'].astype(float).to_numpy()
        inc = inc[np.isfinite(inc)]
        x = df['degradation'].astype(float).to_numpy()
        x = x[np.isfinite(x)]
        dt = df.loc[~df['is_initial'], 'dt'].astype(float).to_numpy()
        dt = dt[np.isfinite(dt)]
        tol = float(self.config['monotone_tolerance'])
        n_units = int(unit_summary['unit'].nunique()) if not unit_summary.empty else 0
        n_obs_total = int(len(df))
        n_inc_total = int(len(inc))
        neg_ratio = float(np.mean(inc < -tol)) if n_inc_total else np.nan
        zero_ratio = float(np.mean(np.abs(inc) <= tol)) if n_inc_total else np.nan
        pos_ratio = float(np.mean(inc > tol)) if n_inc_total else np.nan
        neg_mag = np.sum(np.abs(inc[inc < -tol])) if n_inc_total else np.nan
        total_mag = np.sum(np.abs(inc)) if n_inc_total else np.nan
        neg_mag_ratio = float(neg_mag / total_mag) if np.isfinite(total_mag) and total_mag > TINY else np.nan
        monotone_unit_ratio = float(np.mean(unit_summary['is_monotone'].astype(bool))) if 'is_monotone' in unit_summary.columns and len(unit_summary) else np.nan
        final_values = unit_summary['final_degradation'].astype(float).to_numpy() if 'final_degradation' in unit_summary.columns else np.array([])
        slopes = unit_summary['avg_slope'].astype(float).to_numpy() if 'avg_slope' in unit_summary.columns else np.array([])
        mean_incs = unit_summary['mean_increment'].astype(float).to_numpy() if 'mean_increment' in unit_summary.columns else np.array([])
        std_incs = unit_summary['std_increment'].astype(float).to_numpy() if 'std_increment' in unit_summary.columns else np.array([])
        q_features = {}
        for q in self.config['tail_quantiles']:
            q_features[f'increment_q{q:.2f}'] = float(np.quantile(inc, q)) if n_inc_total else np.nan
        if n_inc_total and np.isfinite(q_features.get('increment_q0.95', np.nan)):
            q95 = q_features['increment_q0.95']
            q50 = float(np.quantile(inc, 0.5))
            right_tail_ratio = float(np.mean(inc > q95))
            right_tail_spread_ratio = float((q95 - q50) / (abs(q50) + TINY))
        else:
            right_tail_ratio = np.nan
            right_tail_spread_ratio = np.nan
        features: Dict[str, Any] = {'schema_version': 'V2-B-02-data-diagnosis-v1', 'created_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'n_units': n_units, 'n_observations_total': n_obs_total, 'n_increments_total': n_inc_total, 'n_obs_mean_per_unit': float(unit_summary['n_obs'].mean()) if len(unit_summary) else np.nan, 'n_obs_min_per_unit': int(unit_summary['n_obs'].min()) if len(unit_summary) else 0, 'n_obs_max_per_unit': int(unit_summary['n_obs'].max()) if len(unit_summary) else 0, 'is_balanced_panel': bool(unit_summary['n_obs'].nunique() == 1) if len(unit_summary) else False, 'time_increment_mean': self.safe_mean(dt), 'time_increment_std': self.safe_std(dt), 'negative_increment_ratio': neg_ratio, 'zero_increment_ratio': zero_ratio, 'positive_increment_ratio': pos_ratio, 'negative_magnitude_ratio': neg_mag_ratio, 'monotone_unit_ratio': monotone_unit_ratio, 'reversal_count_mean': float(unit_summary['reversal_count'].mean()) if len(unit_summary) else np.nan, 'reversal_count_max': int(unit_summary['reversal_count'].max()) if len(unit_summary) else 0, 'increment_mean': self.safe_mean(inc), 'increment_std': self.safe_std(inc), 'increment_cv': self.safe_cv(inc), 'increment_min': float(np.min(inc)) if n_inc_total else np.nan, 'increment_max': float(np.max(inc)) if n_inc_total else np.nan, 'increment_median': float(np.median(inc)) if n_inc_total else np.nan, 'increment_skewness': self.sample_skewness(inc), 'increment_kurtosis_excess': self.sample_kurtosis_excess(inc), 'increment_outlier_ratio_iqr': self.iqr_outlier_ratio(inc, self.config['outlier_iqr_factor']), 'right_tail_ratio_q95': right_tail_ratio, 'right_tail_spread_ratio_q95_median': right_tail_spread_ratio, **q_features, 'degradation_min': float(np.min(x)) if len(x) else np.nan, 'degradation_max': float(np.max(x)) if len(x) else np.nan, 'degradation_final_mean': self.safe_mean(final_values), 'degradation_final_std': self.safe_std(final_values), 'final_value_cv': self.safe_cv(final_values), 'unit_slope_mean': self.safe_mean(slopes), 'unit_slope_std': self.safe_std(slopes), 'unit_slope_cv': self.safe_cv(slopes), 'unit_increment_mean_cv': self.safe_cv(mean_incs), 'unit_increment_std_cv': self.safe_cv(std_incs), 'unit_rate_heterogeneity_level': self.cv_level(self.safe_cv(slopes)), 'unit_mean_increment_heterogeneity_level': self.cv_level(self.safe_cv(mean_incs)), 'unit_volatility_heterogeneity_level': self.cv_level(self.safe_cv(std_incs))}
        features['monotonicity_data_diagnosis'] = self.diagnose_monotonicity(features)
        features['increment_distribution_diagnosis'] = self.diagnose_increment_distribution(features)
        features['heterogeneity_data_diagnosis'] = self.diagnose_heterogeneity(features)
        return features

    def diagnose_monotonicity(self, features: Dict[str, Any]) -> str:
        neg = self.safe_float(features.get('negative_increment_ratio'))
        mono = self.safe_float(features.get('monotone_unit_ratio'))
        neg_mag = self.safe_float(features.get('negative_magnitude_ratio'))
        if not np.isfinite(neg):
            return 'unknown'
        if neg <= self.config['negative_ratio_threshold_low'] and np.isfinite(mono) and (mono >= self.config['monotone_unit_ratio_high']):
            return 'mostly_monotone_accumulative'
        if neg >= self.config['negative_ratio_threshold_medium'] or (np.isfinite(neg_mag) and neg_mag >= self.config['negative_magnitude_threshold_medium']):
            return 'nonmonotone_or_fluctuating'
        return 'weakly_nonmonotone_or_noisy_monotone'

    def diagnose_increment_distribution(self, features: Dict[str, Any]) -> str:
        skew = self.safe_float(features.get('increment_skewness'))
        kurt = self.safe_float(features.get('increment_kurtosis_excess'))
        neg = self.safe_float(features.get('negative_increment_ratio'))
        tags = []
        if np.isfinite(skew):
            if skew > 1.0:
                tags.append('strongly_right_skewed')
            elif skew > 0.3:
                tags.append('moderately_right_skewed')
            elif skew < -0.3:
                tags.append('left_skewed')
            else:
                tags.append('approximately_symmetric')
        if np.isfinite(kurt):
            if kurt > 3.0:
                tags.append('heavy_tailed')
            elif kurt > 1.0:
                tags.append('moderately_heavy_tailed')
            else:
                tags.append('not_heavy_tailed')
        if np.isfinite(neg):
            if neg > self.config['negative_ratio_threshold_medium']:
                tags.append('contains_many_negative_increments')
            elif neg > self.config['negative_ratio_threshold_low']:
                tags.append('contains_some_negative_increments')
            else:
                tags.append('almost_positive_increments')
        return ';'.join(tags) if tags else 'unknown'

    def diagnose_heterogeneity(self, features: Dict[str, Any]) -> str:
        rate = str(features.get('unit_rate_heterogeneity_level', 'unknown'))
        vol = str(features.get('unit_volatility_heterogeneity_level', 'unknown'))
        if rate in {'high', 'very_high'} and vol in {'high', 'very_high'}:
            return 'both_rate_and_volatility_heterogeneity'
        if rate in {'high', 'very_high'}:
            return 'mainly_rate_heterogeneity'
        if vol in {'high', 'very_high'}:
            return 'mainly_volatility_heterogeneity'
        if rate == 'unknown' and vol == 'unknown':
            return 'unknown'
        return 'weak_or_moderate_heterogeneity'

    def fit_r2(self, y: np.ndarray, X: np.ndarray) -> Tuple[float, np.ndarray]:
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        y = y[mask]
        X = X[mask]
        if len(y) < 3:
            return (np.nan, np.full(X.shape[1] if X.ndim == 2 else 1, np.nan))
        try:
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            yhat = X @ beta
            ss_res = float(np.sum((y - yhat) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            if ss_tot <= TINY:
                r2 = 1.0 if ss_res <= TINY else 0.0
            else:
                r2 = 1.0 - ss_res / ss_tot
            return (float(r2), beta)
        except Exception:
            return (np.nan, np.full(X.shape[1] if X.ndim == 2 else 1, np.nan))

    def unit_mean_curve(self, df: pd.DataFrame) -> pd.DataFrame:
        """
    Compute mean degradation curve by time.

    If all units have common times, this is straightforward.
    If observation times are irregular, this still groups by exact time.
    Later versions can add interpolation.
    """
        g = df.groupby('time', as_index=False)['degradation'].mean()
        g = g.rename(columns={'degradation': 'mean_degradation'})
        return g.sort_values('time').reset_index(drop=True)

    def nonlinear_precheck(self, df: pd.DataFrame) -> Dict[str, Any]:
        cfg = self.config['nonlinear_precheck']
        if not bool(cfg['enabled']):
            return {'enabled': False}
        curve = self.unit_mean_curve(df)
        t = curve['time'].astype(float).to_numpy()
        y = curve['mean_degradation'].astype(float).to_numpy()
        mask = np.isfinite(t) & np.isfinite(y)
        t = t[mask]
        y = y[mask]
        if len(t) < int(cfg['min_points']):
            return {'enabled': True, 'status': 'insufficient_points', 'n_points': int(len(t))}
        t0 = float(np.min(t))
        t_shift = t - t0
        t_max = float(np.max(t_shift))
        if t_max <= TINY:
            return {'enabled': True, 'status': 'zero_time_span', 'n_points': int(len(t))}
        t_scaled = t_shift / t_max
        t_pos = np.maximum(t_shift, 0.0)
        X_lin = np.column_stack([np.ones_like(t_shift), t_shift])
        r2_lin, beta_lin = self.fit_r2(y, X_lin)
        best_power = {'r2': -np.inf, 'd': np.nan, 'beta': [np.nan, np.nan]}
        for d in cfg['power_d_grid']:
            z = np.maximum(t_pos, 0.0) ** float(d)
            X = np.column_stack([np.ones_like(z), z])
            r2, beta = self.fit_r2(y, X)
            if np.isfinite(r2) and r2 > best_power['r2']:
                best_power = {'r2': float(r2), 'd': float(d), 'beta': [float(beta[0]), float(beta[1])]}
        best_exp = {'r2': -np.inf, 'd': np.nan, 'beta': [np.nan, np.nan]}
        for d in cfg['exp_d_grid']:
            z = np.expm1(np.clip(float(d) * t_scaled, -60, 60))
            X = np.column_stack([np.ones_like(z), z])
            r2, beta = self.fit_r2(y, X)
            if np.isfinite(r2) and r2 > best_exp['r2']:
                best_exp = {'r2': float(r2), 'd': float(d), 'beta': [float(beta[0]), float(beta[1])]}
        r2_power = float(best_power['r2']) if np.isfinite(best_power['r2']) else np.nan
        r2_exp = float(best_exp['r2']) if np.isfinite(best_exp['r2']) else np.nan
        r2_values = {'linear': self.safe_float(r2_lin), 'power': r2_power, 'exp': r2_exp}
        best_form = max([k for k, v in r2_values.items() if np.isfinite(v)], key=lambda k: r2_values[k], default='unknown')
        best_r2 = r2_values.get(best_form, np.nan)
        nonlinearity_gain_power = r2_power - r2_lin if np.isfinite(r2_power) and np.isfinite(r2_lin) else np.nan
        nonlinearity_gain_exp = r2_exp - r2_lin if np.isfinite(r2_exp) and np.isfinite(r2_lin) else np.nan
        nonlinearity_score = max([v for v in [nonlinearity_gain_power, nonlinearity_gain_exp] if np.isfinite(v)] or [np.nan])
        return {'enabled': True, 'status': 'success', 'n_points': int(len(t)), 'time_min': float(np.min(t)), 'time_max': float(np.max(t)), 'linear_fit_R2': self.safe_float(r2_lin), 'power_fit_R2': r2_power, 'power_best_d': self.safe_float(best_power['d']), 'exp_fit_R2': r2_exp, 'exp_best_d_scaled_time': self.safe_float(best_exp['d']), 'best_time_form_precheck': best_form, 'best_time_form_R2': self.safe_float(best_r2), 'nonlinearity_gain_power_vs_linear': self.safe_float(nonlinearity_gain_power), 'nonlinearity_gain_exp_vs_linear': self.safe_float(nonlinearity_gain_exp), 'nonlinearity_score': self.safe_float(nonlinearity_score)}
