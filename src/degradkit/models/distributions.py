"""WP, GP, IGP, positive-increment TEDP, and WHDP increment laws."""

from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.special import logsumexp
from scipy.stats import norm, gamma, invgauss

from ..inference.options import default_options


def operational_time(time, *, form: str = "linear", d: float = 1.0):
    t = np.asarray(time, dtype=float)
    if not np.isfinite(t).all() or (t < 0).any() or not np.isfinite(d) or d <= 0:
        raise ValueError(
            "Use nonnegative finite times and a positive time-scale parameter."
        )
    if form == "linear":
        return t.copy()
    if form == "power":
        return t**d
    if form == "exp":
        if np.max(d * t, initial=0.0) >= 60:
            raise ValueError(
                "The exponential time scale reaches the source clipping limit. Rescale time."
            )
        return np.expm1(d * t)
    raise ValueError("Unknown time-scale form.")


def _arrays(x, delta):
    x, delta = np.broadcast_arrays(
        np.asarray(x, dtype=float), np.asarray(delta, dtype=float)
    )
    if not np.isfinite(delta).all() or (delta <= 0).any() or not np.isfinite(x).all():
        raise ValueError(
            "Increments must be finite and operational-time intervals must be positive."
        )
    return x, delta


def _weights(parameters):
    families = ("WP", "GP", "IGP")
    weights = np.array(
        [parameters.get("delta_" + family, 0.0) for family in families], dtype=float
    )
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Invalid WHDP component weights.")
    return families, weights / weights.sum()


def _validate_parameters(model, parameters):
    eta, lam = float(parameters["eta"]), float(parameters["lambda"])
    if not np.isfinite(eta) or not np.isfinite(lam) or lam <= 0:
        raise ValueError("Use finite eta and strictly positive lambda.")
    if model != "WP" and eta <= 0:
        raise ValueError(f"{model} requires eta > 0.")
    if model == "TEDP" and (
        not np.isfinite(parameters["rho"]) or parameters["rho"] <= 1
    ):
        raise ValueError(
            "This positive-increment TEDP implementation requires rho > 1."
        )
    return eta, lam


def increment_logpdf(model: str, x, delta, parameters: dict):
    """Evaluate the source increment log density, including its TEDP saddlepoint form."""
    from ..inference.api import ENGINES

    model = str(model).upper()
    if model not in ENGINES:
        raise ValueError("Unknown process family.")
    x, delta = _arrays(x, delta)
    if model == "WHDP":
        families, weights = _weights(parameters)
        terms = []
        for family, weight in zip(families, weights):
            if weight > 0:
                p = {
                    "eta": parameters["eta_" + family],
                    "lambda": parameters["lambda_" + family],
                }
                terms.append(np.log(weight) + increment_logpdf(family, x, delta, p))
        return logsumexp(np.stack(terms), axis=0)
    eta, lam = _validate_parameters(model, parameters)
    engine = ENGINES[model](default_options(model))
    name = {"WP": "wp", "GP": "gp", "IGP": "igp", "TEDP": "tedp"}[model]
    method = getattr(engine, name + "_logpdf_increment")
    if model == "TEDP":
        return method(x, delta, parameters["rho"], eta, lam)
    return method(x, delta, eta, lam)


def _tweedie_cdf(x, delta, parameters, grid_size):
    if x <= 0:
        return 0.0
    eta, lam = _validate_parameters("TEDP", parameters)
    rho = float(parameters["rho"])
    mean = eta * delta
    sd = np.sqrt(eta**rho * delta / lam)
    upper = max(x * 1.25, mean * 10, mean + 12 * sd, 1e-6)
    lower = max(np.finfo(float).tiny ** 0.25, min(mean, x) * 1e-10)
    for _ in range(6):
        grid = np.geomspace(lower, upper, grid_size)
        logp = increment_logpdf("TEDP", grid, delta, parameters)
        peak = np.max(logp)
        if not np.isfinite(peak):
            raise ArithmeticError("No finite TEDP density on the integration grid.")
        density = np.exp(logp - peak)
        area = trapezoid(density, grid)
        if not np.isfinite(area) or area <= 0:
            raise ArithmeticError("TEDP integration failed.")
        cdf = cumulative_trapezoid(density, grid, initial=0) / area
        if density[-1] * upper / area < 1e-7:
            return float(np.clip(np.interp(x, grid, cdf), 0, 1))
        upper *= 2
    raise ArithmeticError("TEDP integration window did not stabilize.")


def increment_cdf(model: str, x, delta, parameters: dict, *, grid_size: int = 4096):
    """Return an exact classical CDF or a normalized numerical TEDP approximation."""
    model = str(model).upper()
    x, delta = _arrays(x, delta)
    if model == "WHDP":
        families, weights = _weights(parameters)
        answer = np.zeros_like(x)
        for family, weight in zip(families, weights):
            if weight > 0:
                p = {
                    "eta": parameters["eta_" + family],
                    "lambda": parameters["lambda_" + family],
                }
                answer += weight * increment_cdf(
                    family, x, delta, p, grid_size=grid_size
                )
        return answer
    if model not in {"WP", "GP", "IGP", "TEDP"}:
        raise ValueError("Unknown process family.")
    eta, lam = _validate_parameters(model, parameters)
    if model == "WP":
        return norm.cdf(x, loc=eta * delta, scale=np.sqrt(delta / lam))
    if model == "GP":
        return gamma.cdf(x, a=lam * delta, scale=eta / lam)
    if model == "IGP":
        return invgauss.cdf(x, mu=eta / (lam * delta), scale=lam * delta**2)
    if int(grid_size) != grid_size or grid_size < 256:
        raise ValueError("grid_size must be an integer of at least 256.")
    values = [
        _tweedie_cdf(float(a), float(b), parameters, grid_size)
        for a, b in zip(x.ravel(), delta.ravel())
    ]
    return np.asarray(values).reshape(x.shape)


def population_nodes(result):
    """Use the same quantile quadrature and support convention as the fitted model."""
    if result.model == "WHDP":
        yield None, None, 1.0
        return
    from ..inference.api import ENGINES

    row, config = result.estimates, result.settings
    engine = ENGINES[result.model](config)
    location = result.random_effect
    count = (
        config["quadrature_nodes_2d"]
        if location == "both"
        else config["quadrature_nodes_1d"]
    )
    grids = {}
    for parameter in ["eta", "lambda"]:
        if location in {parameter, "both"}:
            dist = row["random_effect_dist_" + parameter]
            grids[parameter] = engine.quadrature_nodes(
                dist,
                row[parameter],
                row["cv_" + parameter],
                count,
                positive=(parameter == "lambda" or result.model != "WP"),
            )
        else:
            grids[parameter] = (np.array([row[parameter]]), np.array([1.0]))
    for eta, eta_weight in zip(*grids["eta"]):
        for lam, lam_weight in zip(*grids["lambda"]):
            yield float(eta), float(lam), float(eta_weight * lam_weight)
