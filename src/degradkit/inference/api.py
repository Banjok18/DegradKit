"""Unified entry point for the supplied numerical estimation algorithms."""

from __future__ import annotations

from copy import deepcopy
import warnings

import numpy as np
import pandas as pd

from ..data import DegradationData, unit_groups
from ..results import FitResult
from .options import default_options
from .wiener import WienerEngine
from .gamma import GammaEngine
from .inverse_gaussian import InverseGaussianEngine
from .tweedie import TweedieEngine
from .hybrid import HybridEngine

ENGINES = {
    "WP": WienerEngine,
    "GP": GammaEngine,
    "IGP": InverseGaussianEngine,
    "TEDP": TweedieEngine,
    "WHDP": HybridEngine,
}
DISTRIBUTIONS = {"normal", "lognormal", "gamma", "inverse_gaussian"}


def _update(base, patch):
    for key, value in patch.items():
        if key not in base:
            raise ValueError(f"Unknown numerical option: {key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a dictionary.")
            _update(base[key], value)
        else:
            base[key] = deepcopy(value)


def _validate_options(settings):
    for key in [
        "n_restarts",
        "maxiter",
        "em_max_iter",
        "quadrature_nodes_1d",
        "quadrature_nodes_2d",
        "mstep_maxiter",
        "min_points_per_unit_for_d",
    ]:
        if key in settings and (
            int(settings[key]) != settings[key] or settings[key] < 1
        ):
            raise ValueError(f"{key} must be a positive integer.")
    for key in ["ftol", "gtol", "em_tol", "mstep_ftol", "min_lambda", "min_cv"]:
        if key in settings and (not np.isfinite(settings[key]) or settings[key] <= 0):
            raise ValueError(f"{key} must be finite and positive.")
    for key in ["d_bounds_power", "d_bounds_exp", "rho_bounds"]:
        if key in settings:
            low, high = settings[key]
            if not (0 < low < high and np.isfinite(high)):
                raise ValueError(f"{key} must contain two ordered positive bounds.")
    if "rho_bounds" in settings and settings["rho_bounds"][0] <= 1:
        raise ValueError(
            "This positive-increment TEDP implementation requires rho > 1."
        )
    if "quadrature_prob_low" in settings:
        if (
            not 0
            < settings["quadrature_prob_low"]
            < settings["quadrature_prob_high"]
            < 1
        ):
            raise ValueError("Quadrature probability bounds must lie inside (0, 1).")
    for name, spec in settings.get("random_effects", {}).items():
        low, high = spec["cv_bounds"]
        if not 0 < low <= spec["cv_init"] <= high:
            raise ValueError(f"Invalid initial CV or bounds for {name}.")
    if "rho_estimation" in settings:
        spec = settings["rho_estimation"]
        if (
            spec["strategy"] != "profile_then_refine"
            or spec["fix_rho_in_random_effect_models"] is not False
        ):
            raise ValueError(
                "TEDP fixed effects profile rho; random-effects fits must update rho jointly. Set fix_rho_in_random_effect_models=False."
            )


def _count_parameters(row):
    if row["model"] == "WHDP":
        active = len(row["active_components"].split(","))
        return 2 * active + active - 1 + int(row["time_form"] != "linear")
    count = 2 + int(row["time_form"] != "linear")
    count += {"none": 0, "eta": 1, "lambda": 1, "both": 2}[
        row["random_effect_location"]
    ]
    return count + int(row["model"] == "TEDP")


def fit_model(
    data: DegradationData,
    model: str,
    *,
    time_form: str = "linear",
    random_effect: str = "none",
    eta_dist: str | None = None,
    lambda_dist: str | None = None,
    options: dict | None = None,
) -> FitResult:
    """Fit one process configuration; auto screens power and exponential time scales."""
    if not isinstance(data, DegradationData):
        raise TypeError("data must be returned by prepare_data.")
    data.check_integrity()
    model = str(model).upper()
    if model not in ENGINES:
        raise ValueError(f"Unknown process family: {model}")
    if time_form not in {"linear", "power", "exp", "auto"}:
        raise ValueError("time_form must be linear, power, exp, or auto.")
    if random_effect not in {"none", "eta", "lambda", "both"}:
        raise ValueError("random_effect must be none, eta, lambda, or both.")
    if model == "WHDP" and random_effect != "none":
        raise ValueError("The supplied WHDP model does not include random effects.")
    if (eta_dist is not None and eta_dist not in DISTRIBUTIONS) or (
        lambda_dist is not None and lambda_dist not in DISTRIBUTIONS
    ):
        raise ValueError("Unsupported random-effect distribution.")
    if model in {"GP", "IGP", "TEDP"} and (data.increments["increment"] <= 0).any():
        raise ValueError(
            f"{model} requires strictly positive increments; no rows were removed."
        )
    if random_effect != "none" and data.n_units < 2:
        raise ValueError(
            "Random-effect estimation requires at least two observed units."
        )

    settings = default_options(model)
    if options:
        _update(settings, options)
    if "random_effects" in settings:
        if eta_dist is not None:
            settings["random_effects"]["eta"]["dist"] = eta_dist
        if lambda_dist is not None:
            settings["random_effects"]["lambda"]["dist"] = lambda_dist
        eta_dist = settings["random_effects"]["eta"]["dist"]
        if any(
            spec["dist"] not in DISTRIBUTIONS
            for spec in settings["random_effects"].values()
        ):
            raise ValueError("Unsupported random-effect distribution in options.")
    _validate_options(settings)
    engine = ENGINES[model](settings)
    frame = data.increments.copy()
    forms = list(settings["nonlinear_forms"]) if time_form == "auto" else [time_form]
    if not forms or any(form not in {"linear", "power", "exp"} for form in forms):
        raise ValueError(
            "nonlinear_forms must be a nonempty list of supported time scales."
        )
    candidates, histories, stage_records, profile_records = [], [], [], []
    for form in forms:
        if form == "exp" and settings["d_bounds_exp"][1] * frame["time"].max() >= 60:
            warnings.warn(
                "The exponential search range reaches the source time-scale clipping limit. Rescale time or tighten d_bounds_exp.",
                RuntimeWarning,
            )
        if model == "WHDP":
            if form == "linear":
                row, history = engine.estimate_whdp_linear_fixed(frame)
            else:
                stage = engine.estimate_d_global_profile(frame, form)
                if not stage["success"]:
                    raise ValueError(
                        "WHDP time-scale profiling requires enough observations per unit; no fallback fit was substituted."
                    )
                stage_records.append(stage)
                row, history = engine.estimate_whdp_for_time_form(
                    frame, "nonlinear_fixed", form, stage["d"]
                )
        else:
            prefix = {"WP": "wp", "GP": "gp", "IGP": "igp", "TEDP": "tedp"}[model]
            if form == "linear":
                row = getattr(engine, f"estimate_{prefix}_linear_fixed")(frame)
            else:
                row = getattr(engine, f"estimate_{prefix}_nonlinear_fixed_for_form")(
                    frame, form
                )
            history = pd.DataFrame()
            if model == "TEDP":
                row, profile = row
                profile_records.extend(profile.to_dict("records"))
            if random_effect != "none":
                if (
                    model == "WP"
                    and random_effect in {"eta", "both"}
                    and eta_dist != "normal"
                    and row["eta"] <= 0
                ):
                    raise ValueError(
                        "Positive-support eta random effects require a positive initial drift. Use normal eta effects for nonpositive WP drift."
                    )
                suffix = {"eta": "eta", "lambda": "lambda", "both": "both"}[
                    random_effect
                ]
                row, history = getattr(engine, f"estimate_{prefix}_re_{suffix}")(
                    frame, unit_groups(frame), form, row
                )
                row["case"] = f"{form}_RE_{random_effect}"
        row["source_k"] = row["k"]
        row["k"] = _count_parameters(row)
        candidates.append(row)
        histories.append(history)

    from ..comparison import information_criteria

    for row in candidates:
        row.update(information_criteria(row["loglik"], row["k"], row["n"]))
    criterion = settings["selection_criterion"]
    if criterion not in {"AIC", "BIC", "AICc"}:
        raise ValueError("selection_criterion must be AIC, BIC, or AICc.")
    scores = [row[criterion] for row in candidates]
    best_index = int(np.argmin(scores))
    if len(candidates) > 1 and not np.isfinite(scores[best_index]):
        raise ValueError(
            "No finite model-selection score. Use more increments or another information criterion."
        )
    if not np.isfinite(candidates[best_index]["loglik"]):
        raise ValueError("No finite fitted likelihood.")
    selected = candidates[best_index]
    metadata = {
        "time_scale_stage": stage_records,
        "rho_profile": profile_records,
        "likelihood": "saddlepoint" if model == "TEDP" else "exact_increment_density",
        "information_criterion_sample_size": "increments",
        "rho_estimated": model == "TEDP",
        "rho_estimation_scope": (
            "joint_random_effect_iteration"
            if model == "TEDP" and random_effect != "none"
            else "fixed_effect_profile_then_optional_refinement" if model == "TEDP" else None
        ),
        "random_effect_algorithm": (
            "posterior_moment_EM_style" if random_effect != "none" else None
        ),
    }
    result = FitResult(
        selected,
        data.signature,
        data.n_units,
        deepcopy(settings),
        histories[best_index],
        pd.DataFrame(candidates),
        metadata,
    )
    if not result.converged:
        warnings.warn(
            "The selected numerical fit did not meet its convergence criterion; inspect result.history and result.estimates.",
            RuntimeWarning,
        )
    return result
