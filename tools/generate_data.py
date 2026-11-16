"""Optional simulation utility; not part of the installed DegradKit package."""

from __future__ import annotations
import math
import warnings
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.special import gammaln


def Lambda(t: np.ndarray | float, d: float, nonlinear_type: str) -> np.ndarray:
    t_arr = np.asarray(t, dtype=float)
    if nonlinear_type == "power":
        return np.maximum(t_arr, 0.0) ** d
    if nonlinear_type == "exp":
        z = np.clip(d * t_arr, -60.0, 60.0)
        return np.expm1(z)
    raise ValueError("nonlinear_type must be 'power' or 'exp'.")


def make_times(
    rng: np.random.Generator,
    n_measurements: int,
    time_interval: float,
    mode: str,
    jitter: float,
) -> np.ndarray:
    if n_measurements < 1:
        raise ValueError("n_measurements_per_product must be at least 1.")
    if time_interval <= 0:
        raise ValueError("time_interval must be positive.")
    if jitter < 0:
        raise ValueError("random_time_jitter must be nonnegative.")
    if mode == "equal":
        times = np.arange(n_measurements + 1, dtype=float) * time_interval
        if jitter > 0:
            noise = rng.normal(0.0, jitter, size=n_measurements + 1)
            noise[0] = 0.0
            times = times + noise
            times[0] = 0.0
            times[1:] = np.maximum(times[1:], 1e-12)
            times = np.sort(times)
            for k in range(1, len(times)):
                if times[k] <= times[k - 1]:
                    times[k] = times[k - 1] + 1e-12
        return times
    if mode == "random":
        interval_sd = jitter if jitter > 0 else 0.1 * time_interval
        intervals = rng.normal(time_interval, interval_sd, size=n_measurements)
        intervals = np.maximum(intervals, 1e-12)
        times = np.r_[0.0, np.cumsum(intervals)]
        return times
    raise ValueError("time_grid must be 'equal' or 'random'.")


POSITIVE_DISTS = {"lognormal", "gamma", "inverse_gaussian"}
ALL_RE_DISTS = {"normal", "lognormal", "gamma", "inverse_gaussian"}


@dataclass
class UnitParams:
    eta: float
    lam: float
    rho: float
    eta_re_enabled: bool = False
    lambda_re_enabled: bool = False
    eta_re_dist: str = "none"
    lambda_re_dist: str = "none"
    eta_re_cv: float = 0.0
    lambda_re_cv: float = 0.0


def _sample_positive_normal(
    rng: np.random.Generator,
    mean: float,
    sd: float,
    min_positive: float = 1e-12,
    max_trials: int = 5000,
) -> float:
    for _ in range(max_trials):
        val = rng.normal(mean, sd)
        if val > min_positive:
            return float(val)
    warnings.warn(
        f"Positive normal resampling failed after {max_trials} trials; using clipped value. mean={mean}, sd={sd}",
        RuntimeWarning,
    )
    return float(max(mean, min_positive))


def sample_re_value(
    rng: np.random.Generator,
    mean: float,
    dist: str,
    cv: float,
    require_positive: bool,
    param_name: str,
) -> float:
    dist = str(dist).lower()
    if dist not in ALL_RE_DISTS:
        raise ValueError(f"Unsupported random-effect dist for {param_name}: {dist}")
    if cv < 0:
        raise ValueError(f"cv must be nonnegative for {param_name}.")
    if cv == 0:
        return float(mean)
    if require_positive and mean <= 0:
        raise ValueError(
            f"{param_name} requires a positive population mean when random effects are used. Got mean={mean}."
        )
    if dist in POSITIVE_DISTS and mean <= 0:
        raise ValueError(
            f"{param_name} uses {dist}, which requires a positive population mean. Got mean={mean}."
        )
    if dist == "normal":
        sd = abs(mean) * cv
        if require_positive:
            return _sample_positive_normal(rng, mean, sd)
        return float(rng.normal(mean, sd))
    if dist == "lognormal":
        sigma2 = math.log(1.0 + cv * cv)
        sigma = math.sqrt(sigma2)
        mu = math.log(mean) - 0.5 * sigma2
        return float(rng.lognormal(mean=mu, sigma=sigma))
    if dist == "gamma":
        shape = 1.0 / (cv * cv)
        scale = mean / shape
        return float(rng.gamma(shape=shape, scale=scale))
    if dist == "inverse_gaussian":
        scale = mean / (cv * cv)
        return float(rng.wald(mean=mean, scale=scale))
    raise RuntimeError("Unreachable random-effect distribution branch.")


def model_requires_positive_eta(model_type: str, rho: float) -> bool:
    model_type = model_type.upper()
    if model_type == "WP":
        return False
    if model_type in {"GP", "IGP"}:
        return True
    if model_type == "TEDP":
        return not math.isclose(float(rho), 0.0, abs_tol=1e-12)
    return True


def build_unit_params_for_single_model(
    rng: np.random.Generator, cfg: Dict[str, Any], unit_id: int
) -> UnitParams:
    model_type = cfg["model_type"].upper()
    base = cfg["single_process_params"]
    if model_type == "WP":
        rho = 0.0
    elif model_type == "GP":
        rho = 2.0
    elif model_type == "IGP":
        rho = 3.0
    elif model_type == "TEDP":
        rho = float(base["rho"])
    else:
        raise ValueError(
            f"build_unit_params_for_single_model does not support {model_type}."
        )
    eta_pop = float(base["eta"])
    lam_pop = float(base["lam"])
    if lam_pop <= 0:
        raise ValueError("single_process_params['lam'] must be positive.")
    positive_eta = model_requires_positive_eta(model_type, rho)
    if positive_eta and eta_pop <= 0:
        raise ValueError(f"{model_type} requires eta > 0. Got eta={eta_pop}.")
    re_cfg = cfg.get("random_effects", {})
    re_enabled = bool(re_cfg.get("enabled", False)) and model_type != "WHDP"
    location = str(re_cfg.get("location", "none")).lower()
    if not re_enabled:
        location = "none"
    if location not in {"none", "eta", "lambda", "both"}:
        raise ValueError(
            "random_effects['location'] must be 'none', 'eta', 'lambda', or 'both'."
        )
    eta_i = eta_pop
    lam_i = lam_pop
    eta_re_enabled = location in {"eta", "both"}
    lambda_re_enabled = location in {"lambda", "both"}
    eta_dist = "none"
    lam_dist = "none"
    eta_cv = 0.0
    lam_cv = 0.0
    if eta_re_enabled:
        eta_re = re_cfg.get("eta", {})
        eta_dist = str(eta_re.get("dist", "gamma")).lower()
        eta_cv = float(eta_re.get("cv", 0.0))
        eta_i = sample_re_value(
            rng=rng,
            mean=eta_pop,
            dist=eta_dist,
            cv=eta_cv,
            require_positive=positive_eta,
            param_name=f"eta(unit={unit_id})",
        )
    if lambda_re_enabled:
        lam_re = re_cfg.get("lambda", {})
        lam_dist = str(lam_re.get("dist", "gamma")).lower()
        lam_cv = float(lam_re.get("cv", 0.0))
        lam_i = sample_re_value(
            rng=rng,
            mean=lam_pop,
            dist=lam_dist,
            cv=lam_cv,
            require_positive=True,
            param_name=f"lambda(unit={unit_id})",
        )
    if lam_i <= 0:
        raise ValueError(f"lambda_i must be positive. unit={unit_id}, lambda_i={lam_i}")
    if positive_eta and eta_i <= 0:
        raise ValueError(f"eta_i must be positive. unit={unit_id}, eta_i={eta_i}")
    return UnitParams(
        eta=float(eta_i),
        lam=float(lam_i),
        rho=float(rho),
        eta_re_enabled=eta_re_enabled,
        lambda_re_enabled=lambda_re_enabled,
        eta_re_dist=eta_dist,
        lambda_re_dist=lam_dist,
        eta_re_cv=eta_cv,
        lambda_re_cv=lam_cv,
    )


def sample_increment_wp(
    rng: np.random.Generator, dL: float, eta: float, lam: float
) -> float:
    if lam <= 0:
        raise ValueError("WP lambda must be positive.")
    dL = max(float(dL), 1e-12)
    mu = eta * dL
    sigma = math.sqrt(dL / lam)
    return float(rng.normal(loc=mu, scale=sigma))


def sample_increment_gp(
    rng: np.random.Generator, dL: float, eta: float, lam: float
) -> float:
    if eta <= 0:
        raise ValueError("GP eta must be positive.")
    if lam <= 0:
        raise ValueError("GP lambda must be positive.")
    dL = max(float(dL), 1e-12)
    shape = lam * dL
    scale = eta / lam
    return float(rng.gamma(shape=shape, scale=scale))


def sample_increment_igp(
    rng: np.random.Generator, dL: float, eta: float, lam: float
) -> float:
    if eta <= 0:
        raise ValueError("IGP eta must be positive.")
    if lam <= 0:
        raise ValueError("IGP lambda must be positive.")
    dL = max(float(dL), 1e-12)
    mu = eta * dL
    scale = lam * dL**2
    return float(rng.wald(mean=mu, scale=scale))


def _tedp_unit_deviance(x: np.ndarray, eta: float, rho: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    eps = 1e-300
    x_safe = np.maximum(x, eps)
    eta_safe = max(float(eta), eps)
    if math.isclose(rho, 1.0, abs_tol=1e-12):
        return 2.0 * (x_safe * np.log(x_safe / eta_safe) - (x_safe - eta_safe))
    if math.isclose(rho, 2.0, abs_tol=1e-12):
        return 2.0 * (np.log(eta_safe / x_safe) + x_safe / eta_safe - 1.0)
    return 2.0 * (
        x_safe ** (2.0 - rho) / ((1.0 - rho) * (2.0 - rho))
        - x_safe * eta_safe ** (1.0 - rho) / (1.0 - rho)
        + eta_safe ** (2.0 - rho) / (2.0 - rho)
    )


def _tedp_logpdf_positive(
    y: np.ndarray, dL: float, eta: float, lam: float, rho: float
) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    eps = 1e-300
    y_safe = np.maximum(y, eps)
    dL = max(float(dL), 1e-12)
    x = y_safe / dL
    dev = _tedp_unit_deviance(x, eta=eta, rho=rho)
    log_prefactor = 0.5 * (
        math.log(lam)
        - math.log(2.0 * math.pi)
        - (1.0 - rho) * math.log(dL)
        - rho * np.log(y_safe)
    )
    log_expo = -0.5 * lam * dL * dev
    return log_prefactor + log_expo


def sample_increment_tedp(
    rng: np.random.Generator,
    dL: float,
    eta: float,
    lam: float,
    rho: float,
    sampler_cfg: Dict[str, Any],
) -> float:
    if lam <= 0:
        raise ValueError("TEDP lambda must be positive.")
    if math.isclose(rho, 0.0, abs_tol=1e-12):
        return sample_increment_wp(rng, dL, eta, lam)
    if math.isclose(rho, 2.0, abs_tol=1e-12):
        return sample_increment_gp(rng, dL, eta, lam)
    if math.isclose(rho, 3.0, abs_tol=1e-12):
        return sample_increment_igp(rng, dL, eta, lam)
    if eta <= 0:
        raise ValueError("General TEDP sampler requires eta > 0.")
    dL = max(float(dL), 1e-12)
    grid_size = int(sampler_cfg.get("grid_size", 5000))
    upper_std_multiple = float(sampler_cfg.get("upper_std_multiple", 9.0))
    min_positive = float(sampler_cfg.get("min_positive", 1e-10))
    mean = eta * dL
    var = eta**rho * dL / lam
    sd = math.sqrt(max(var, 1e-18))
    y_min = min_positive
    y_max = max(mean + upper_std_multiple * sd, mean * 5.0, min_positive * 100.0)
    linear_grid = np.linspace(y_min, y_max, grid_size)
    if y_max / y_min > 100:
        geo_grid = np.geomspace(y_min, y_max, grid_size // 2)
        grid = np.unique(np.r_[linear_grid, geo_grid])
    else:
        grid = linear_grid
    logp = _tedp_logpdf_positive(grid, dL=dL, eta=eta, lam=lam, rho=rho)
    finite = np.isfinite(logp)
    if not np.any(finite):
        warnings.warn(
            "TEDP grid log-density is invalid; returning mean increment.",
            RuntimeWarning,
        )
        return float(mean)
    grid = grid[finite]
    logp = logp[finite]
    logp = logp - np.max(logp)
    p = np.exp(np.clip(logp, -745.0, 50.0))
    total = np.sum(p)
    if not np.isfinite(total) or total <= 0:
        warnings.warn(
            "TEDP grid density normalization failed; returning mean increment.",
            RuntimeWarning,
        )
        return float(mean)
    p = p / total
    return float(rng.choice(grid, p=p))


def sample_increment_by_model(
    rng: np.random.Generator,
    model_type: str,
    dL: float,
    params: UnitParams,
    sampler_cfg: Dict[str, Any],
) -> Tuple[float, int, str]:
    model_type = model_type.upper()
    if model_type == "WP":
        return (sample_increment_wp(rng, dL, params.eta, params.lam), 1, "WP")
    if model_type == "GP":
        return (sample_increment_gp(rng, dL, params.eta, params.lam), 2, "GP")
    if model_type == "IGP":
        return (sample_increment_igp(rng, dL, params.eta, params.lam), 3, "IGP")
    if model_type == "TEDP":
        return (
            sample_increment_tedp(
                rng, dL, params.eta, params.lam, params.rho, sampler_cfg
            ),
            4,
            "TEDP",
        )
    raise ValueError(f"Unsupported single model_type: {model_type}")


def sample_increment_whdp(
    rng: np.random.Generator, dL: float, whdp_cfg: Dict[str, Any]
) -> Tuple[float, int, str, float, float, float]:
    delta = np.asarray(whdp_cfg["delta"], dtype=float)
    if np.any(delta < 0):
        raise ValueError("WHDP delta must be nonnegative.")
    if delta.sum() <= 0:
        raise ValueError("WHDP delta must have positive sum.")
    delta = delta / delta.sum()
    component_index = int(rng.choice(3, p=delta))
    if component_index == 0:
        p = whdp_cfg["params"]["WP"]
        inc = sample_increment_wp(rng, dL, float(p["eta"]), float(p["lam"]))
        return (inc, 1, "WP", float(p["eta"]), float(p["lam"]), 0.0)
    if component_index == 1:
        p = whdp_cfg["params"]["GP"]
        inc = sample_increment_gp(rng, dL, float(p["eta"]), float(p["lam"]))
        return (inc, 2, "GP", float(p["eta"]), float(p["lam"]), 2.0)
    p = whdp_cfg["params"]["IGP"]
    inc = sample_increment_igp(rng, dL, float(p["eta"]), float(p["lam"]))
    return (inc, 3, "IGP", float(p["eta"]), float(p["lam"]), 3.0)


def validate_cfg(cfg: Dict[str, Any]) -> None:
    model_type = str(cfg["model_type"]).upper()
    if model_type not in {"WP", "GP", "IGP", "TEDP", "WHDP"}:
        raise ValueError("model_type must be 'WP', 'GP', 'IGP', 'TEDP', or 'WHDP'.")
    if int(cfg["n_products"]) <= 0:
        raise ValueError("n_products must be positive.")
    if int(cfg["n_measurements_per_product"]) < 1:
        raise ValueError("n_measurements_per_product must be at least 1.")
    if float(cfg["time_interval"]) <= 0:
        raise ValueError("time_interval must be positive.")
    if float(cfg["d_true"]) <= 0:
        raise ValueError("d_true must be positive.")
    if str(cfg["nonlinear_type"]) not in {"power", "exp"}:
        raise ValueError("nonlinear_type must be 'power' or 'exp'.")
    if model_type != "WHDP":
        base = cfg["single_process_params"]
        eta = float(base["eta"])
        lam = float(base["lam"])
        rho = float(base["rho"])
        if model_type == "WP":
            rho_eff = 0.0
        elif model_type == "GP":
            rho_eff = 2.0
        elif model_type == "IGP":
            rho_eff = 3.0
        else:
            rho_eff = rho
        if lam <= 0:
            raise ValueError("single_process_params['lam'] must be positive.")
        if model_requires_positive_eta(model_type, rho_eff) and eta <= 0:
            raise ValueError(f"{model_type} requires eta > 0. Got eta={eta}.")
        re = cfg.get("random_effects", {})
        if bool(re.get("enabled", False)):
            loc = str(re.get("location", "none")).lower()
            if loc not in {"none", "eta", "lambda", "both"}:
                raise ValueError(
                    "random_effects['location'] must be 'none', 'eta', 'lambda', or 'both'."
                )
            for key in ["eta", "lambda"]:
                if loc in {key, "both"}:
                    dist = str(re.get(key, {}).get("dist", "gamma")).lower()
                    cv = float(re.get(key, {}).get("cv", 0.0))
                    if dist not in ALL_RE_DISTS:
                        raise ValueError(
                            f"Unsupported {key} random-effect dist: {dist}"
                        )
                    if cv < 0:
                        raise ValueError(f"{key} random-effect cv must be nonnegative.")
            if loc in {"eta", "both"}:
                eta_dist = str(re.get("eta", {}).get("dist", "gamma")).lower()
                if eta_dist in POSITIVE_DISTS and eta <= 0:
                    raise ValueError(
                        f"eta random effect uses {eta_dist}, requiring positive eta. Got eta={eta}."
                    )
    else:
        whdp = cfg["whdp"]
        delta = np.asarray(whdp["delta"], dtype=float)
        if len(delta) != 3:
            raise ValueError("WHDP delta must have length 3: [WP, GP, IGP].")
        if np.any(delta < 0) or not np.isfinite(delta).all() or delta.sum() <= 0:
            raise ValueError("WHDP delta must be nonnegative and have positive sum.")
        for comp in ["WP", "GP", "IGP"]:
            p = whdp["params"][comp]
            if float(p["lam"]) <= 0:
                raise ValueError(f"WHDP {comp} lambda must be positive.")
        if float(whdp["params"]["GP"]["eta"]) <= 0:
            raise ValueError("WHDP GP eta must be positive.")
        if float(whdp["params"]["IGP"]["eta"]) <= 0:
            raise ValueError("WHDP IGP eta must be positive.")
        if bool(cfg.get("random_effects", {}).get("enabled", False)):
            warnings.warn(
                "random_effects is enabled, but model_type='WHDP'. Random effects are ignored for WHDP in this script.",
                RuntimeWarning,
            )


def simulate_single_process_dataset(
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(cfg["seed"]))
    model_type = str(cfg["model_type"]).upper()
    all_rows: List[Dict[str, Any]] = []
    unit_rows: List[Dict[str, Any]] = []
    for unit_id in range(1, int(cfg["n_products"]) + 1):
        times = make_times(
            rng=rng,
            n_measurements=int(cfg["n_measurements_per_product"]),
            time_interval=float(cfg["time_interval"]),
            mode=str(cfg["time_grid"]),
            jitter=float(cfg["random_time_jitter"]),
        )
        L = Lambda(times, float(cfg["d_true"]), str(cfg["nonlinear_type"]))
        dL_arr = np.maximum(np.diff(L), 1e-12)
        dt_arr = np.diff(times)
        unit_params = build_unit_params_for_single_model(rng, cfg, unit_id)
        y_total = 0.0
        unit_rows.append(
            {
                "unit": unit_id,
                "model": model_type,
                "eta_population": float(cfg["single_process_params"]["eta"]),
                "lambda_population": float(cfg["single_process_params"]["lam"]),
                "rho": unit_params.rho,
                "d": float(cfg["d_true"]),
                "eta_unit": unit_params.eta,
                "lambda_unit": unit_params.lam,
                "eta_random": unit_params.eta_re_enabled,
                "lambda_random": unit_params.lambda_re_enabled,
                "eta_distribution": unit_params.eta_re_dist,
                "lambda_distribution": unit_params.lambda_re_dist,
                "eta_cv": unit_params.eta_re_cv,
                "lambda_cv": unit_params.lambda_re_cv,
            }
        )
        for j in range(1, len(times)):
            dL = float(dL_arr[j - 1])
            dt = float(dt_arr[j - 1])
            inc, dist_idx, sub_model = sample_increment_by_model(
                rng=rng,
                model_type=model_type,
                dL=dL,
                params=unit_params,
                sampler_cfg=cfg["tedp_sampler"],
            )
            y_total += inc
            all_rows.append(
                {
                    "unit": unit_id,
                    "time": float(times[j]),
                    "dt": dt,
                    "operational_time": float(L[j]),
                    "operational_increment": dL,
                    "increment": float(inc),
                    "degradation": float(y_total),
                    "model": model_type,
                    "component_index": int(dist_idx),
                    "component": sub_model,
                    "eta_population": float(cfg["single_process_params"]["eta"]),
                    "lambda_population": float(cfg["single_process_params"]["lam"]),
                    "eta_unit": unit_params.eta,
                    "lambda_unit": unit_params.lam,
                    "rho": unit_params.rho,
                    "d": float(cfg["d_true"]),
                    "eta_random": unit_params.eta_re_enabled,
                    "lambda_random": unit_params.lambda_re_enabled,
                    "eta_distribution": unit_params.eta_re_dist,
                    "lambda_distribution": unit_params.lambda_re_dist,
                    "eta_cv": unit_params.eta_re_cv,
                    "lambda_cv": unit_params.lambda_re_cv,
                }
            )
    df = pd.DataFrame(all_rows)
    unit_params_df = pd.DataFrame(unit_rows)
    return (df, unit_params_df)


def simulate_whdp_dataset(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(cfg["seed"]))
    whdp_cfg = cfg["whdp"]
    delta = np.asarray(whdp_cfg["delta"], dtype=float)
    delta = delta / delta.sum()
    all_rows: List[Dict[str, Any]] = []
    unit_rows: List[Dict[str, Any]] = []
    for unit_id in range(1, int(cfg["n_products"]) + 1):
        times = make_times(
            rng=rng,
            n_measurements=int(cfg["n_measurements_per_product"]),
            time_interval=float(cfg["time_interval"]),
            mode=str(cfg["time_grid"]),
            jitter=float(cfg["random_time_jitter"]),
        )
        L = Lambda(times, float(cfg["d_true"]), str(cfg["nonlinear_type"]))
        dL_arr = np.maximum(np.diff(L), 1e-12)
        dt_arr = np.diff(times)
        y_total = 0.0
        unit_rows.append(
            {
                "unit": unit_id,
                "model": "WHDP",
                "d": float(cfg["d_true"]),
                "delta_WP": float(delta[0]),
                "delta_GP": float(delta[1]),
                "delta_IGP": float(delta[2]),
                "random_effect": "not_used",
            }
        )
        for j in range(1, len(times)):
            dL = float(dL_arr[j - 1])
            dt = float(dt_arr[j - 1])
            inc, dist_idx, sub_model, eta_val, lam_val, rho_val = sample_increment_whdp(
                rng=rng, dL=dL, whdp_cfg=whdp_cfg
            )
            y_total += inc
            all_rows.append(
                {
                    "unit": unit_id,
                    "time": float(times[j]),
                    "dt": dt,
                    "operational_time": float(L[j]),
                    "operational_increment": dL,
                    "increment": float(inc),
                    "degradation": float(y_total),
                    "model": "WHDP",
                    "component_index": int(dist_idx),
                    "component": sub_model,
                    "eta_population": eta_val,
                    "lambda_population": lam_val,
                    "eta_unit": eta_val,
                    "lambda_unit": lam_val,
                    "rho": rho_val,
                    "d": float(cfg["d_true"]),
                    "eta_random": False,
                    "lambda_random": False,
                    "eta_distribution": "none",
                    "lambda_distribution": "none",
                    "eta_cv": 0.0,
                    "lambda_cv": 0.0,
                    "delta_WP": float(delta[0]),
                    "delta_GP": float(delta[1]),
                    "delta_IGP": float(delta[2]),
                }
            )
    df = pd.DataFrame(all_rows)
    unit_params_df = pd.DataFrame(unit_rows)
    return (df, unit_params_df)


def simulate_dataset(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    model_type = str(cfg["model_type"]).upper()
    if model_type == "WHDP":
        return simulate_whdp_dataset(cfg)
    return simulate_single_process_dataset(cfg)


_DEFAULT_CONFIG = {
    "model_type": "TEDP",
    "n_products": 10,
    "n_measurements_per_product": 20,
    "time_interval": 1.0,
    "time_grid": "equal",
    "random_time_jitter": 0.0,
    "nonlinear_type": "power",
    "d_true": 0.7,
    "single_process_params": {"eta": 2.0, "lam": 15.0, "rho": 2.8},
    "random_effects": {
        "enabled": True,
        "location": "both",
        "eta": {"dist": "gamma", "cv": 0.25},
        "lambda": {"dist": "gamma", "cv": 0.2},
    },
    "whdp": {
        "delta": [0.0, 0.55, 0.45],
        "params": {
            "WP": {"rho": 0, "eta": -0.5, "lam": 0.1},
            "GP": {"rho": 2, "eta": 0.22, "lam": 15.0},
            "IGP": {"rho": 3, "eta": 0.3, "lam": 2.0},
        },
    },
    "tedp_sampler": {
        "grid_size": 5000,
        "upper_std_multiple": 9.0,
        "min_positive": 1e-10,
    },
    "seed": 11,
}


def default_config():
    return deepcopy(_DEFAULT_CONFIG)


def generate(config=None):
    """Return observation and unit-parameter tables without writing output files."""
    cfg = default_config() if config is None else deepcopy(config)
    validate_cfg(cfg)
    return simulate_dataset(cfg)
