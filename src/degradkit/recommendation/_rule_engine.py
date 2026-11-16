"""Evidence mappings and process-specific rule scores from the supplied source."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Tuple
import time
import numpy as np
import pandas as pd
from .profiles import LEGACY_COEFFICIENTS, validated_score_profile

TINY = 1e-12
_DEFAULTS = {'priority_thresholds': {'high': 70, 'medium': 40, 'low': 15}, 'thresholds': {'negative_increment_ratio_low': 0.01, 'negative_increment_ratio_medium': 0.05, 'negative_increment_ratio_high': 0.1, 'negative_magnitude_ratio_medium': 0.05, 'monotone_unit_ratio_high': 0.8, 'monotone_unit_ratio_medium': 0.6, 'skewness_moderate': 0.3, 'skewness_high': 1.0, 'kurtosis_moderate': 1.0, 'kurtosis_high': 3.0, 'outlier_ratio_medium': 0.05, 'outlier_ratio_high': 0.1, 'cv_low': 0.1, 'cv_medium': 0.25, 'cv_high': 0.5, 'nonlinearity_gain_small': 0.005, 'nonlinearity_gain_medium': 0.02, 'nonlinearity_gain_high': 0.05, 'n_units_small': 8, 'n_units_medium': 20, 'n_increments_small': 50, 'n_increments_medium': 200}, 'baseline_models': ['WP', 'GP', 'IGP', 'TEDP', 'WHDP'], 'random_effect_distributions': ['normal', 'gamma', 'lognormal', 'inverse_gaussian'], 'always_include_fixed_benchmarks': True, 'include_whdp_if_mixture_evidence': True, 'default_positive_re_dist': 'gamma', 'alternative_positive_re_dist': 'lognormal', 'default_wp_eta_re_dist': 'normal', 'downgrade_complex_models_for_small_data': True}

class RuleEngine:

    def __init__(self):
        self.config = deepcopy(_DEFAULTS)

    def safe_float(self, x: Any, default: float=np.nan) -> float:
        try:
            v = float(x)
            return v if np.isfinite(v) else default
        except Exception:
            return default

    def safe_int(self, x: Any, default: int=0) -> int:
        try:
            if x is None:
                return default
            v = int(float(x))
            return v
        except Exception:
            return default

    def clamp_score(self, x: float) -> float:
        if not np.isfinite(x):
            return 0.0
        return float(max(0.0, min(100.0, x)))

    def priority_from_score(self, score: float) -> str:
        th = self.config['priority_thresholds']
        score = self.clamp_score(score)
        if score >= th['high']:
            return 'high'
        if score >= th['medium']:
            return 'medium'
        if score >= th['low']:
            return 'low'
        return 'not_recommended'

    def evidence_level(self, score: float) -> str:
        score = self.clamp_score(score)
        if score >= 70:
            return 'strong'
        if score >= 40:
            return 'moderate'
        if score >= 15:
            return 'weak'
        return 'none'

    def add_reason(self, reasons: List[str], condition: bool, text: str) -> None:
        if condition:
            reasons.append(text)

    def get_feature(self, diagnosis: Dict[str, Any], key: str, default: float=np.nan) -> float:
        features = diagnosis.get('feature_summary', {})
        return self.safe_float(features.get(key, default), default=default)

    def get_text(self, d: Dict[str, Any], path: List[str], default: str='') -> str:
        cur: Any = d
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return str(cur) if cur is not None else default

    def compute_evidence_scores(self, user_input: Dict[str, Any], diagnosis: Dict[str, Any]) -> Dict[str, Any]:
        features = diagnosis.get('feature_summary', {})
        nonlinear = diagnosis.get('nonlinear_time_precheck', {})
        th = self.config['thresholds']
        neg_ratio = self.get_feature(diagnosis, 'negative_increment_ratio')
        neg_mag = self.get_feature(diagnosis, 'negative_magnitude_ratio')
        mono_ratio = self.get_feature(diagnosis, 'monotone_unit_ratio')
        skew = self.get_feature(diagnosis, 'increment_skewness')
        kurt = self.get_feature(diagnosis, 'increment_kurtosis_excess')
        outlier = self.get_feature(diagnosis, 'increment_outlier_ratio_iqr')
        unit_slope_cv = self.get_feature(diagnosis, 'unit_slope_cv')
        unit_inc_mean_cv = self.get_feature(diagnosis, 'unit_increment_mean_cv')
        unit_inc_std_cv = self.get_feature(diagnosis, 'unit_increment_std_cv')
        n_units = self.safe_int(features.get('n_units', 0))
        n_inc = self.safe_int(features.get('n_increments_total', 0))
        theoretical_mono = self.get_text(user_input, ['mechanism_priors', 'theoretical_monotonicity'], 'unknown')
        possible_recovery = self.get_text(user_input, ['mechanism_priors', 'possible_recovery_or_rebound'], 'unknown')
        possible_noise = self.get_text(user_input, ['mechanism_priors', 'possible_measurement_noise'], 'unknown')
        possible_mixture = self.get_text(user_input, ['mechanism_priors', 'possible_mixture_mechanism'], 'unknown')
        prior_rate_het = self.get_text(user_input, ['mechanism_priors', 'unit_to_unit_rate_heterogeneity'], 'unknown')
        prior_vol_het = self.get_text(user_input, ['mechanism_priors', 'unit_to_unit_volatility_heterogeneity'], 'unknown')
        monotone_score = 0.0
        if np.isfinite(neg_ratio):
            if neg_ratio <= th['negative_increment_ratio_low']:
                monotone_score += 35
            elif neg_ratio <= th['negative_increment_ratio_medium']:
                monotone_score += 20
            elif neg_ratio <= th['negative_increment_ratio_high']:
                monotone_score += 5
            else:
                monotone_score -= 20
        if np.isfinite(mono_ratio):
            if mono_ratio >= th['monotone_unit_ratio_high']:
                monotone_score += 35
            elif mono_ratio >= th['monotone_unit_ratio_medium']:
                monotone_score += 20
            else:
                monotone_score -= 15
        if np.isfinite(neg_mag):
            if neg_mag <= th['negative_magnitude_ratio_medium']:
                monotone_score += 15
            else:
                monotone_score -= 15
        if theoretical_mono == 'monotone_accumulative':
            monotone_score += 20
        elif theoretical_mono == 'nonmonotone_fluctuating':
            monotone_score -= 25
        nonmonotone_score = 0.0
        if np.isfinite(neg_ratio):
            if neg_ratio >= th['negative_increment_ratio_high']:
                nonmonotone_score += 40
            elif neg_ratio >= th['negative_increment_ratio_medium']:
                nonmonotone_score += 30
            elif neg_ratio >= th['negative_increment_ratio_low']:
                nonmonotone_score += 15
        if np.isfinite(neg_mag) and neg_mag >= th['negative_magnitude_ratio_medium']:
            nonmonotone_score += 25
        if np.isfinite(mono_ratio):
            if mono_ratio < th['monotone_unit_ratio_medium']:
                nonmonotone_score += 25
            elif mono_ratio < th['monotone_unit_ratio_high']:
                nonmonotone_score += 10
        if theoretical_mono == 'nonmonotone_fluctuating':
            nonmonotone_score += 25
        if possible_recovery == 'yes':
            nonmonotone_score += 15
        if possible_noise == 'yes':
            nonmonotone_score += 8
        right_skew_score = 0.0
        if np.isfinite(skew):
            if skew >= th['skewness_high']:
                right_skew_score += 40
            elif skew >= th['skewness_moderate']:
                right_skew_score += 25
            elif skew > 0:
                right_skew_score += 10
        if monotone_score > 40:
            right_skew_score += 15
        heavy_tail_score = 0.0
        if np.isfinite(kurt):
            if kurt >= th['kurtosis_high']:
                heavy_tail_score += 40
            elif kurt >= th['kurtosis_moderate']:
                heavy_tail_score += 25
        if np.isfinite(outlier):
            if outlier >= th['outlier_ratio_high']:
                heavy_tail_score += 25
            elif outlier >= th['outlier_ratio_medium']:
                heavy_tail_score += 15
        if np.isfinite(skew) and skew >= th['skewness_high']:
            heavy_tail_score += 10
        mixture_score = 0.0
        if possible_mixture == 'yes':
            mixture_score += 35
        elif possible_mixture == 'unknown':
            mixture_score += 5
        if heavy_tail_score >= 40:
            mixture_score += 20
        if np.isfinite(outlier) and outlier >= th['outlier_ratio_high']:
            mixture_score += 15
        if np.isfinite(skew) and abs(skew) >= th['skewness_high']:
            mixture_score += 10
        eta_re_score = 0.0
        if np.isfinite(unit_slope_cv):
            if unit_slope_cv >= th['cv_high']:
                eta_re_score += 45
            elif unit_slope_cv >= th['cv_medium']:
                eta_re_score += 30
            elif unit_slope_cv >= th['cv_low']:
                eta_re_score += 15
        if np.isfinite(unit_inc_mean_cv):
            if unit_inc_mean_cv >= th['cv_high']:
                eta_re_score += 30
            elif unit_inc_mean_cv >= th['cv_medium']:
                eta_re_score += 20
            elif unit_inc_mean_cv >= th['cv_low']:
                eta_re_score += 10
        if prior_rate_het == 'yes':
            eta_re_score += 20
        elif prior_rate_het == 'no':
            eta_re_score -= 10
        lambda_re_score = 0.0
        if np.isfinite(unit_inc_std_cv):
            if unit_inc_std_cv >= th['cv_high']:
                lambda_re_score += 50
            elif unit_inc_std_cv >= th['cv_medium']:
                lambda_re_score += 35
            elif unit_inc_std_cv >= th['cv_low']:
                lambda_re_score += 15
        if prior_vol_het == 'yes':
            lambda_re_score += 20
        elif prior_vol_het == 'no':
            lambda_re_score -= 10
        nonlinearity_score_raw = self.safe_float(nonlinear.get('nonlinearity_score', np.nan))
        nonlinearity_score = 0.0
        if np.isfinite(nonlinearity_score_raw):
            if nonlinearity_score_raw >= th['nonlinearity_gain_high']:
                nonlinearity_score += 70
            elif nonlinearity_score_raw >= th['nonlinearity_gain_medium']:
                nonlinearity_score += 50
            elif nonlinearity_score_raw >= th['nonlinearity_gain_small']:
                nonlinearity_score += 30
            else:
                nonlinearity_score += 10
        data_size_score = 0.0
        if n_units >= th['n_units_medium']:
            data_size_score += 40
        elif n_units >= th['n_units_small']:
            data_size_score += 25
        else:
            data_size_score += 10
        if n_inc >= th['n_increments_medium']:
            data_size_score += 40
        elif n_inc >= th['n_increments_small']:
            data_size_score += 25
        else:
            data_size_score += 10
        data_size_score = self.clamp_score(data_size_score)
        variance_power_flexibility_score = self.clamp_score(0.35 * self.clamp_score(right_skew_score) + 0.35 * self.clamp_score(heavy_tail_score) + 0.2 * data_size_score + 0.1 * max(self.clamp_score(eta_re_score), self.clamp_score(lambda_re_score)))
        return {'monotone_evidence_score': self.clamp_score(monotone_score), 'nonmonotone_evidence_score': self.clamp_score(nonmonotone_score), 'right_skew_evidence_score': self.clamp_score(right_skew_score), 'heavy_tail_evidence_score': self.clamp_score(heavy_tail_score), 'mixture_evidence_score': self.clamp_score(mixture_score), 'eta_random_effect_evidence_score': self.clamp_score(eta_re_score), 'lambda_random_effect_evidence_score': self.clamp_score(lambda_re_score), 'nonlinearity_evidence_score': self.clamp_score(nonlinearity_score), 'data_adequacy_score': data_size_score, 'variance_power_flexibility_evidence_score': variance_power_flexibility_score, 'evidence_levels': {'monotone': self.evidence_level(monotone_score), 'nonmonotone': self.evidence_level(nonmonotone_score), 'right_skew': self.evidence_level(right_skew_score), 'heavy_tail': self.evidence_level(heavy_tail_score), 'mixture': self.evidence_level(mixture_score), 'eta_random_effect': self.evidence_level(eta_re_score), 'lambda_random_effect': self.evidence_level(lambda_re_score), 'nonlinearity': self.evidence_level(nonlinearity_score), 'data_adequacy': self.evidence_level(data_size_score), 'variance_power_flexibility': self.evidence_level(variance_power_flexibility_score)}, 'raw_features_used': {'negative_increment_ratio': neg_ratio, 'negative_magnitude_ratio': neg_mag, 'monotone_unit_ratio': mono_ratio, 'increment_skewness': skew, 'increment_kurtosis_excess': kurt, 'increment_outlier_ratio_iqr': outlier, 'unit_slope_cv': unit_slope_cv, 'unit_increment_mean_cv': unit_inc_mean_cv, 'unit_increment_std_cv': unit_inc_std_cv, 'n_units': n_units, 'n_increments_total': n_inc, 'nonlinearity_score_raw': nonlinearity_score_raw}}

    def get_score_profile(self, user_input):
        profile = (user_input.get('modeling_preferences') or {}).get('score_profile')
        return validated_score_profile(profile or {'version': 'legacy-v1', 'coefficients': LEGACY_COEFFICIENTS})

    def recommend_baseline_models(self, user_input: Dict[str, Any], diagnosis: Dict[str, Any], evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
        coefficients = self.get_score_profile(user_input)['coefficients']
        prefs_scope = self.get_text(user_input, ['modeling_preferences', 'candidate_model_scope'], 'auto')
        mono = evidence['monotone_evidence_score']
        nonmono = evidence['nonmonotone_evidence_score']
        skew = evidence['right_skew_evidence_score']
        tail = evidence['heavy_tail_evidence_score']
        mix = evidence['mixture_evidence_score']
        data = evidence['data_adequacy_score']
        flexibility = evidence['variance_power_flexibility_evidence_score']
        features = evidence['raw_features_used']
        recs = []
        wp_components = {'base': coefficients['WP']['base'], 'nonmonotone_evidence': coefficients['WP']['nonmonotone_evidence'] * nonmono, 'heavy_tail_evidence': coefficients['WP']['heavy_tail_evidence'] * tail, 'monotone_penalty': coefficients['WP']['monotone_penalty'] * mono}
        wp_score = sum(wp_components.values())
        wp_reasons: List[str] = []
        self.add_reason(wp_reasons, nonmono >= 40, 'negative increments or fluctuation indicate a non-monotone degradation pattern')
        self.add_reason(wp_reasons, self.get_text(user_input, ['mechanism_priors', 'possible_recovery_or_rebound'], 'unknown') == 'yes', 'user prior indicates possible recovery/rebound or negative increments')
        self.add_reason(wp_reasons, mono >= 70, 'strong monotone evidence weakens the need for WP')
        recs.append(self.make_model_rec('WP', wp_score, wp_reasons, wp_components))
        gp_components = {'base': coefficients['GP']['base'], 'monotone_evidence': coefficients['GP']['monotone_evidence'] * mono, 'right_skew_evidence': coefficients['GP']['right_skew_evidence'] * skew, 'nonmonotone_penalty': coefficients['GP']['nonmonotone_penalty'] * nonmono, 'heavy_tail_penalty': coefficients['GP']['heavy_tail_penalty'] * tail}
        gp_score = sum(gp_components.values())
        gp_reasons: List[str] = []
        self.add_reason(gp_reasons, mono >= 40, 'mostly positive and monotone increments support a gamma-process-type model')
        self.add_reason(gp_reasons, skew >= 25, 'right-skewed positive increments are consistent with GP')
        self.add_reason(gp_reasons, nonmono >= 40, 'frequent negative increments weaken a strictly monotone GP assumption')
        recs.append(self.make_model_rec('GP', gp_score, gp_reasons, gp_components))
        igp_components = {'base': coefficients['IGP']['base'], 'monotone_evidence': coefficients['IGP']['monotone_evidence'] * mono, 'right_skew_evidence': coefficients['IGP']['right_skew_evidence'] * skew, 'heavy_tail_evidence': coefficients['IGP']['heavy_tail_evidence'] * tail, 'nonmonotone_penalty': coefficients['IGP']['nonmonotone_penalty'] * nonmono}
        igp_score = sum(igp_components.values())
        igp_reasons: List[str] = []
        self.add_reason(igp_reasons, mono >= 40, 'monotone degradation supports positive-support process candidates')
        self.add_reason(igp_reasons, tail >= 40, 'heavy-tailed increments support IGP as a competing monotone model')
        self.add_reason(igp_reasons, skew >= 25, 'right-skewed increments are compatible with IGP')
        recs.append(self.make_model_rec('IGP', igp_score, igp_reasons, igp_components))
        tedp_components = {'base': coefficients['TEDP']['base'], 'monotone_evidence': coefficients['TEDP']['monotone_evidence'] * mono, 'right_skew_evidence': coefficients['TEDP']['right_skew_evidence'] * skew, 'heavy_tail_evidence': coefficients['TEDP']['heavy_tail_evidence'] * tail, 'nonmonotone_evidence': coefficients['TEDP']['nonmonotone_evidence'] * nonmono, 'variance_power_flexibility_bonus': coefficients['TEDP']['variance_power_flexibility_bonus'] * flexibility}
        tedp_score = sum(tedp_components.values())
        tedp_reasons: List[str] = []
        self.add_reason(tedp_reasons, skew >= 25 or tail >= 25, 'TEDP can flexibly adjust distribution shape through rho')
        self.add_reason(tedp_reasons, flexibility >= 40 and data >= 40, 'the data support estimating rho instead of fixing it at a GP-like or IGP-like special case')
        self.add_reason(tedp_reasons, mono >= 40, 'TEDP covers positive-support monotone degradation families')
        self.add_reason(tedp_reasons, nonmono >= 40, 'TEDP can be retained as a flexible candidate, but WP should also be checked for non-monotone data')
        recs.append(self.make_model_rec('TEDP', tedp_score, tedp_reasons, tedp_components))
        whdp_components = {'base': coefficients['WHDP']['base'], 'mixture_evidence': coefficients['WHDP']['mixture_evidence'] * mix, 'heavy_tail_evidence': coefficients['WHDP']['heavy_tail_evidence'] * tail, 'right_skew_evidence': coefficients['WHDP']['right_skew_evidence'] * skew, 'monotone_evidence': coefficients['WHDP']['monotone_evidence'] * mono}
        whdp_score = sum(whdp_components.values())
        whdp_reasons: List[str] = []
        self.add_reason(whdp_reasons, mix >= 40, 'mixture mechanism evidence supports WHDP')
        self.add_reason(whdp_reasons, tail >= 40, 'heavy tails or outliers may be explained by mixed components')
        self.add_reason(whdp_reasons, self.get_text(user_input, ['mechanism_priors', 'possible_mixture_mechanism'], 'unknown') == 'yes', 'user prior explicitly suggests multiple degradation mechanisms')
        recs.append(self.make_model_rec('WHDP', whdp_score, whdp_reasons, whdp_components))
        if prefs_scope == 'all':
            for r in recs:
                if r['priority'] == 'not_recommended':
                    r['priority'] = 'low'
                    r['score'] = max(r['score'], 20)
                    r['reasons'].append('user requested comparison of all baseline models')
        elif prefs_scope == 'monotone_only':
            for r in recs:
                if r['model'] == 'WP':
                    r['score'] = min(r['score'], 20)
                    r['priority'] = self.priority_from_score(r['score'])
                    r['reasons'].append('user requested monotone-model preference')
        elif prefs_scope == 'nonmonotone_only':
            for r in recs:
                if r['model'] in {'GP', 'IGP', 'WHDP'}:
                    r['score'] = min(r['score'], 25)
                    r['priority'] = self.priority_from_score(r['score'])
                    r['reasons'].append('user requested non-monotone-model preference')
        if prefs_scope != 'auto':
            for row in recs:
                difference = row['score'] - sum(row['score_components'].values())
                if abs(difference) > 0.0001:
                    row['score_components']['candidate_scope_adjustment'] = round(difference, 6)
        if self.config['downgrade_complex_models_for_small_data'] and data < 40:
            for r in recs:
                if r['model'] in {'TEDP', 'WHDP'} and r['priority'] == 'high':
                    r['priority'] = 'medium'
                    r['reasons'].append('data size is limited; complex model priority is downgraded')
        recs = sorted(recs, key=lambda x: x['score'], reverse=True)
        return recs

    def make_model_rec(self, model: str, score: float, reasons: List[str], score_components: Dict[str, float] | None=None) -> Dict[str, Any]:
        raw_score = score
        score = self.clamp_score(score)
        score_components = dict(score_components or {'total': raw_score})
        if score != raw_score:
            score_components['score_clipping_adjustment'] = score - raw_score
        if not reasons:
            reasons = ['no strong evidence; retained only as a low-priority candidate']
        return {'model': model, 'score': round(score, 3), 'priority': self.priority_from_score(score), 'reasons': reasons, 'score_components': {key: round(float(value), 6) for key, value in (score_components or {'total': score}).items()}}

    def recommend_random_effects(self, user_input: Dict[str, Any], diagnosis: Dict[str, Any], evidence: Dict[str, Any], model_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        re_scope = self.get_text(user_input, ['modeling_preferences', 'candidate_random_effect_scope'], 'auto')
        eta_score = evidence['eta_random_effect_evidence_score']
        lam_score = evidence['lambda_random_effect_evidence_score']
        data_score = evidence['data_adequacy_score']
        eta_priority = self.priority_from_score(eta_score)
        lam_priority = self.priority_from_score(lam_score)
        if re_scope == 'none':
            eta_use = False
            lam_use = False
            eta_priority = 'not_recommended'
            lam_priority = 'not_recommended'
        elif re_scope == 'eta_only':
            eta_use = True
            lam_use = False
            eta_priority = self.max_priority(eta_priority, 'medium')
            lam_priority = 'not_recommended'
        elif re_scope == 'lambda_only':
            eta_use = False
            lam_use = True
            eta_priority = 'not_recommended'
            lam_priority = self.max_priority(lam_priority, 'medium')
        elif re_scope == 'both':
            eta_use = True
            lam_use = True
            eta_priority = self.max_priority(eta_priority, 'medium')
            lam_priority = self.max_priority(lam_priority, 'medium')
        elif re_scope == 'all':
            eta_use = True
            lam_use = True
            eta_priority = self.max_priority(eta_priority, 'medium')
            lam_priority = self.max_priority(lam_priority, 'medium')
        else:
            eta_use = eta_score >= 40
            lam_use = lam_score >= 40
        if data_score < 40 and eta_use and lam_use:
            both_note = 'data size is limited; eta/lambda single random effects should be validated before using both'
        else:
            both_note = ''
        eta_reasons = []
        self.add_reason(eta_reasons, eta_score >= 70, 'strong unit-to-unit degradation-rate heterogeneity')
        self.add_reason(eta_reasons, 40 <= eta_score < 70, 'moderate unit-to-unit degradation-rate heterogeneity')
        self.add_reason(eta_reasons, self.get_text(user_input, ['mechanism_priors', 'unit_to_unit_rate_heterogeneity'], 'unknown') == 'yes', 'user prior indicates rate heterogeneity')
        if not eta_reasons:
            eta_reasons.append('no strong evidence for eta random effect')
        lam_reasons = []
        self.add_reason(lam_reasons, lam_score >= 70, 'strong unit-to-unit volatility/dispersion heterogeneity')
        self.add_reason(lam_reasons, 40 <= lam_score < 70, 'moderate unit-to-unit volatility/dispersion heterogeneity')
        self.add_reason(lam_reasons, self.get_text(user_input, ['mechanism_priors', 'unit_to_unit_volatility_heterogeneity'], 'unknown') == 'yes', 'user prior indicates volatility heterogeneity')
        if not lam_reasons:
            lam_reasons.append('no strong evidence for lambda random effect')
        high_models = [r['model'] for r in model_recs if r['priority'] in {'high', 'medium', 'low'}]
        includes_wp = 'WP' in high_models
        positive_model_dominant = any((m in high_models for m in ['GP', 'IGP', 'TEDP', 'WHDP']))
        eta_dists = []
        if includes_wp:
            eta_dists.append(self.config['default_wp_eta_re_dist'])
        if positive_model_dominant:
            eta_dists.extend([self.config['default_positive_re_dist'], self.config['alternative_positive_re_dist']])
        if evidence['heavy_tail_evidence_score'] >= 40:
            eta_dists.append('inverse_gaussian')
        eta_dists = self.unique_keep_order(eta_dists)
        lambda_dists = [self.config['default_positive_re_dist'], self.config['alternative_positive_re_dist']]
        if evidence['heavy_tail_evidence_score'] >= 40 or lam_score >= 70:
            lambda_dists.append('inverse_gaussian')
        lambda_dists = self.unique_keep_order(lambda_dists)
        return {'eta': {'use': bool(eta_use), 'score': round(self.clamp_score(eta_score), 3), 'priority': eta_priority, 'candidate_distributions': eta_dists, 'default_distribution': eta_dists[0] if eta_dists else self.config['default_positive_re_dist'], 'reasons': eta_reasons}, 'lambda': {'use': bool(lam_use), 'score': round(self.clamp_score(lam_score), 3), 'priority': lam_priority, 'candidate_distributions': lambda_dists, 'default_distribution': lambda_dists[0] if lambda_dists else self.config['default_positive_re_dist'], 'reasons': lam_reasons}, 'both': {'use': bool(eta_use and lam_use), 'priority': 'high' if eta_use and lam_use and (eta_score >= 70) and (lam_score >= 70) else 'medium' if eta_use and lam_use else 'not_recommended', 'note': both_note}}

    def max_priority(self, a: str, b: str) -> str:
        order = {'not_recommended': 0, 'low': 1, 'medium': 2, 'high': 3}
        inv = {v: k for k, v in order.items()}
        return inv[max(order.get(a, 0), order.get(b, 0))]

    def unique_keep_order(self, items: List[str]) -> List[str]:
        out = []
        seen = set()
        for x in items:
            if x not in seen:
                out.append(x)
                seen.add(x)
        return out

    def recommend_time_forms(self, diagnosis: Dict[str, Any], evidence: Dict[str, Any]) -> Dict[str, Any]:
        nonlinear = diagnosis.get('nonlinear_time_precheck', {})
        best = str(nonlinear.get('best_time_form_precheck', 'unknown'))
        score = evidence['nonlinearity_evidence_score']
        forms = ['linear']
        reasons = ['linear_fixed is retained as a benchmark']
        if best in {'power', 'exp'}:
            forms.append(best)
            reasons.append(f'{best} time form has the best precheck fit')
        elif best == 'linear':
            reasons.append('linear time trend has the best precheck fit')
        else:
            forms.extend(['power', 'exp'])
            reasons.append('time-form precheck is inconclusive; compare power and exp')
        if score >= 40:
            for f in ['power', 'exp']:
                if f not in forms:
                    forms.append(f)
            reasons.append('nonlinearity evidence supports comparing power and exponential time forms')
        return {'recommended_time_forms': self.unique_keep_order(forms), 'best_time_form_precheck': best, 'nonlinearity_score': round(score, 3), 'nonlinearity_priority': self.priority_from_score(score), 'reasons': reasons}

    def recommend_estimation_cases(self, random_effects: Dict[str, Any]) -> List[str]:
        cases = []
        if self.config['always_include_fixed_benchmarks']:
            cases.extend(['linear_fixed', 'nonlinear_fixed'])
        if random_effects['eta']['use']:
            cases.append('nonlinear_RE_eta')
        if random_effects['lambda']['use']:
            cases.append('nonlinear_RE_lambda')
        if random_effects['both']['use']:
            cases.append('nonlinear_RE_both')
        return self.unique_keep_order(cases)

    def build_suggested_v2d_config(self, model_recs: List[Dict[str, Any]], random_effects: Dict[str, Any], time_forms: Dict[str, Any], estimation_cases: List[str]) -> Dict[str, Any]:
        baseline_models = [r['model'] for r in model_recs if r['priority'] in {'high', 'medium', 'low'}]
        if not baseline_models:
            baseline_models = [r['model'] for r in model_recs[:2]]
        return {'baseline_models': baseline_models, 'estimate_cases_common': estimation_cases, 'time_forms': time_forms['recommended_time_forms'], 'random_effects': {'eta': {'use': bool(random_effects['eta']['use']), 'candidate_dists': random_effects['eta']['candidate_distributions'], 'default_dist': random_effects['eta']['default_distribution']}, 'lambda': {'use': bool(random_effects['lambda']['use']), 'candidate_dists': random_effects['lambda']['candidate_distributions'], 'default_dist': random_effects['lambda']['default_distribution']}}, 'notes': ['This is a rule-based pre-estimation recommendation.', 'Validate candidates by parameter estimation, information criteria, and diagnostics.', 'WHDP has no random effects in the current toolkit implementation.']}

    def build_rule_recommendation(self, user_input: Dict[str, Any], diagnosis: Dict[str, Any]) -> Dict[str, Any]:
        evidence = self.compute_evidence_scores(user_input, diagnosis)
        model_recs = self.recommend_baseline_models(user_input, diagnosis, evidence)
        random_effects = self.recommend_random_effects(user_input, diagnosis, evidence, model_recs)
        time_forms = self.recommend_time_forms(diagnosis, evidence)
        estimation_cases = self.recommend_estimation_cases(random_effects)
        v2d_config = self.build_suggested_v2d_config(model_recs, random_effects, time_forms, estimation_cases)
        feature_summary = diagnosis.get('feature_summary', {})
        nonlinear_summary = diagnosis.get('nonlinear_time_precheck', {})
        return {'schema_version': 'V2-B-03-rule-recommendation-v1', 'created_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'recommendation_type': 'rule_based', 'score_profile': self.get_score_profile(user_input), 'evidence_scores': evidence, 'baseline_model_recommendation': model_recs, 'random_effect_recommendation': random_effects, 'time_form_recommendation': time_forms, 'recommended_estimation_cases': estimation_cases, 'suggested_v2d_config': v2d_config, 'validation_plan': {'inference': 'Run parameter estimation for the recommended baseline models and estimation cases.', 'comparison': 'Compare log-likelihood, AIC, BIC and AICc across all fitted candidates.', 'reliability': 'Evaluate lifetime distributions, reliability, finite-horizon quantiles and restricted means.'}, 'important_notes': ['The rule-based recommendation is deterministic and reproducible.', 'The recommendation is not the final model decision.', 'Independent LLM assessment is fused after rule scoring; statistical validation follows estimation.'], 'diagnosis_summary_used': {'feature_summary': feature_summary, 'nonlinear_time_precheck': nonlinear_summary}}
