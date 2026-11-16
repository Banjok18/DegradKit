import unittest
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from scipy.stats import norm, gamma, invgauss

from degradkit import (
    prepare_data,
    fit_model,
    compare_models,
    diagnose_fit,
    assess_reliability,
    information_criteria,
    FitResult,
)
from degradkit.models import increment_logpdf, increment_cdf, operational_time
from degradkit.inference.api import ENGINES
from degradkit.inference.options import default_options
from degradkit.data import unit_groups


def observed_data():
    frame = pd.read_csv(
        Path(__file__).resolve().parents[1] / "examples" / "degradation.csv"
    )
    return prepare_data(frame)


def manual_result(model="WP", **parameters):
    row = {
        "model": model,
        "time_form": "linear",
        "random_effect_location": "none",
        "case": "linear_fixed",
        "converged": True,
        "eta": 0.5,
        "lambda": 2.0,
        "d": 1.0,
        "loglik": 0.0,
        "n": 20,
        "k": 2,
    }
    row.update(parameters)
    return FitResult(row, "manual-parameters", 1, default_options(model))


class TestData(unittest.TestCase):
    def test_sorting_baseline_and_irregular_increments(self):
        frame = pd.DataFrame(
            {
                "specimen": ["a", "a", "a", "b", "b"],
                "cycle": [4.0, 0.0, 1.0, 3.0, 0.0],
                "capacity": [7.0, 10.0, 9.0, 6.0, 8.0],
            }
        )
        data = prepare_data(
            frame,
            unit="specimen",
            time="cycle",
            value="capacity",
            direction="decreasing",
            baseline={"a": 10.0, "b": 8.0},
        )
        assert_allclose(data.increments["increment"], [1.0, 2.0, 2.0])
        assert_allclose(data.increments["dt"], [1.0, 3.0, 3.0])
        self.assertEqual(data.n_units, 2)
        self.assertEqual(data.n_increments, 3)
        data.check_integrity()

    def test_missing_origin_uses_stated_baseline(self):
        frame = pd.DataFrame(
            {"unit": [1, 1], "time": [2.0, 5.0], "degradation": [1.0, 4.0]}
        )
        data = prepare_data(frame)
        assert_allclose(data.increments["increment"], [1.0, 3.0])
        assert_allclose(data.increments["dt"], [2.0, 3.0])

    def test_duplicate_and_nonfinite_observations_rejected(self):
        frame = pd.DataFrame(
            {"unit": [1, 1], "time": [1.0, 1.0], "degradation": [1.0, 2.0]}
        )
        with self.assertRaises(ValueError):
            prepare_data(frame)
        frame.loc[1, "time"] = 2.0
        frame.loc[1, "degradation"] = np.nan
        with self.assertRaises(ValueError):
            prepare_data(frame)

    def test_mutation_is_detected(self):
        data = observed_data()
        data.increments.loc[0, "increment"] += 1
        with self.assertRaises(ValueError):
            fit_model(data, "WP")


class TestIncrementLaws(unittest.TestCase):
    def test_classical_densities_match_scipy(self):
        x = np.array([0.2, 0.8, 2.1])
        delta = np.array([0.5, 1.0, 2.0])
        eta, lam = 0.7, 3.0
        p = {"eta": eta, "lambda": lam}
        expected = {
            "WP": norm.logpdf(x, eta * delta, np.sqrt(delta / lam)),
            "GP": gamma.logpdf(x, a=lam * delta, scale=eta / lam),
            "IGP": invgauss.logpdf(x, mu=eta / (lam * delta), scale=lam * delta**2),
        }
        for model, values in expected.items():
            with self.subTest(model=model):
                assert_allclose(
                    increment_logpdf(model, x, delta, p), values, rtol=1e-12, atol=1e-12
                )

    def test_positive_support_and_scalar_cdf(self):
        p = {"eta": 0.7, "lambda": 3.0}
        for model in ["GP", "IGP"]:
            self.assertEqual(float(increment_cdf(model, -0.1, 1.0, p)), 0.0)
            self.assertTrue(np.isneginf(increment_logpdf(model, -0.1, 1.0, p)))

    def test_tweedie_igp_limit_and_normalized_gamma_limit(self):
        x = np.array([0.1, 0.6, 1.5])
        p = {"eta": 0.8, "lambda": 3.0, "rho": 3.0}
        assert_allclose(
            increment_logpdf("TEDP", x, 1.1, p),
            increment_logpdf("IGP", x, 1.1, p),
            atol=1e-10,
        )
        p["rho"] = 2.0
        assert_allclose(
            increment_cdf("TEDP", x, 1.1, p), increment_cdf("GP", x, 1.1, p), atol=2e-5
        )

    def test_mixture_density_matches_weighted_components(self):
        x = np.array([-0.3, 0.5, 1.2])
        row = {"delta_WP": 0.2, "delta_GP": 0.5, "delta_IGP": 0.3}
        expected = np.zeros(3)
        for family, weight in [("WP", 0.2), ("GP", 0.5), ("IGP", 0.3)]:
            row["eta_" + family], row["lambda_" + family] = 0.8, 2.0
            expected += weight * np.exp(
                increment_logpdf(family, x, 1.0, {"eta": 0.8, "lambda": 2.0})
            )
        assert_allclose(np.exp(increment_logpdf("WHDP", x, 1.0, row)), expected)

    def test_time_transformations_do_not_mutate_input(self):
        t = np.array([0.0, 1.0, 2.0])
        answer = operational_time(t)
        answer[1] = 99
        assert_allclose(t, [0.0, 1.0, 2.0])
        assert_allclose(operational_time(t, form="power", d=2), [0.0, 1.0, 4.0])


class TestFitting(unittest.TestCase):
    def test_wiener_closed_form_and_diagnostics_preserve_data(self):
        data = observed_data()
        result = fit_model(data, "WP")
        x, dt = (
            data.increments["increment"].to_numpy(),
            data.increments["dt"].to_numpy(),
        )
        eta = x.sum() / dt.sum()
        precision = len(x) / np.sum((x - eta * dt) ** 2 / dt)
        assert_allclose(
            [result.parameters["eta"], result.parameters["lambda"]], [eta, precision]
        )
        checks = diagnose_fit(data, result)
        self.assertTrue(np.isfinite(checks.metrics["pp_rmse"]))
        self.assertEqual(checks.metrics["n"], len(x))
        data.check_integrity()
        fit_model(data, "GP", options={"n_restarts": 1, "maxiter": 100})

    def test_fixed_fits_for_all_families_and_time_scales(self):
        data = observed_data()
        for model in ["WP", "GP", "IGP", "TEDP", "WHDP"]:
            for form in ["linear", "power", "exp"]:
                opts = (
                    {"n_restarts": 1, "maxiter": 100}
                    if model != "WHDP"
                    else {"em_max_iter": 8, "mstep_maxiter": 50}
                )
                if model == "TEDP":
                    opts["rho_estimation"] = {"rho_grid": [2.2, 2.8]}
                with self.subTest(model=model, form=form), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    result = fit_model(data, model, time_form=form, options=opts)
                    self.assertTrue(np.isfinite(result.loglik))
                    self.assertEqual(result.time_form, form)
                    checks = diagnose_fit(data, result, cdf_grid_size=1024)
                    self.assertTrue(np.isfinite(checks.values["pit"]).all())
                    self.assertEqual(result.estimates["n"], data.n_increments)

    def test_random_effect_paths_and_parameter_counts(self):
        data = observed_data()
        for model in ["WP", "GP", "IGP", "TEDP"]:
            for location in ["eta", "lambda", "both"]:
                opts = {
                    "n_restarts": 1,
                    "maxiter": 60,
                    "em_max_iter": 3,
                    "quadrature_nodes_1d": 5,
                    "quadrature_nodes_2d": 3,
                }
                if model == "TEDP":
                    opts["rho_estimation"] = {"rho_grid": [2.2, 2.8]}
                with (
                    self.subTest(model=model, location=location),
                    warnings.catch_warnings(),
                ):
                    warnings.simplefilter("ignore", RuntimeWarning)
                    result = fit_model(
                        data, model, random_effect=location, options=opts
                    )
                    self.assertTrue(np.isfinite(result.loglik))
                    self.assertEqual(
                        result.estimates["k"],
                        2 + (2 if location == "both" else 1) + (model == "TEDP"),
                    )
                    self.assertFalse(result.history.empty)
                    life = assess_reliability(result, np.linspace(0.0, 20.0, 51), 15.0)
                    self.assertTrue(np.isfinite(life.curves["cdf"]).all())
                    diagnose_fit(data, result, cdf_grid_size=512)

    def test_unit_marginal_likelihood_integrates_each_unit_jointly(self):
        data = observed_data()
        config = default_options("GP")
        config["quadrature_nodes_1d"] = 5
        engine = ENGINES["GP"](config)
        groups = unit_groups(data.increments)
        _, nodes, qweights, total = engine.em_eta_e_step(
            groups, "linear", 1.0, 4.0, 0.2, 1.0, "gamma"
        )
        from scipy.special import logsumexp

        expected = 0.0
        for group in groups:
            dt = group["t"] - group["previous_time"]
            log_values = [
                np.sum(gamma.logpdf(group["dy"], a=4.0 * dt, scale=eta / 4.0))
                for eta in nodes
            ]
            expected += logsumexp(np.asarray(log_values) + np.log(qweights + 1e-12))
        self.assertAlmostEqual(total, expected, places=9)

    def test_all_four_effect_families(self):
        data = observed_data()
        for family in ["normal", "lognormal", "gamma", "inverse_gaussian"]:
            with self.subTest(family=family), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = fit_model(
                    data,
                    "GP",
                    random_effect="eta",
                    eta_dist=family,
                    options={
                        "n_restarts": 1,
                        "maxiter": 40,
                        "em_max_iter": 3,
                        "quadrature_nodes_1d": 5,
                    },
                )
                self.assertTrue(np.isfinite(result.loglik))

    def test_nonpositive_increments_are_not_silently_removed(self):
        data = prepare_data(
            pd.DataFrame(
                {
                    "unit": [1, 1, 1],
                    "time": [1.0, 2.0, 3.0],
                    "degradation": [0.5, 0.4, 0.9],
                }
            )
        )
        for model in ["GP", "IGP", "TEDP"]:
            with self.subTest(model=model), self.assertRaises(ValueError):
                fit_model(data, model)
        self.assertEqual(data.n_increments, 3)

    def test_auto_screens_only_the_declared_nonlinear_forms(self):
        result = fit_model(
            observed_data(),
            "WP",
            time_form="auto",
            options={"n_restarts": 1, "maxiter": 120},
        )
        self.assertEqual(set(result.candidates["time_form"]), {"power", "exp"})
        self.assertAlmostEqual(
            result.estimates["AICc"], result.candidates["AICc"].min()
        )


class TestComparison(unittest.TestCase):
    def test_information_criteria_and_insufficient_aicc(self):
        score = information_criteria(-10.0, 2, 20)
        self.assertEqual(score["AIC"], 24.0)
        self.assertAlmostEqual(score["BIC"], 20 + 2 * np.log(20))
        self.assertAlmostEqual(score["AICc"], 24 + 12 / 17)
        self.assertTrue(np.isinf(information_criteria(-10.0, 2, 3)["AICc"]))

    def test_same_data_enforced_and_weights_sum_to_one(self):
        data = observed_data()
        first = fit_model(data, "WP")
        second = fit_model(data, "GP", options={"n_restarts": 1, "maxiter": 100})
        table = compare_models([first, second])
        self.assertAlmostEqual(table["weight"].sum(), 1.0)
        self.assertEqual(table["delta_AICc"].min(), 0.0)
        other = deepcopy(second)
        other.data_signature = "different-observations"
        with self.assertRaises(ValueError):
            compare_models([first, other])


class TestReliability(unittest.TestCase):
    def test_wiener_first_passage_matches_inverse_gaussian(self):
        result = manual_result(eta=0.8, **{"lambda": 3.0})
        times = np.linspace(0.0, 20.0, 201)
        omega = 1.5
        life = assess_reliability(result, times, omega)
        mean, shape = omega / 0.8, omega**2 * 3.0
        expected = invgauss.cdf(times, mu=mean / shape, scale=shape)
        assert_allclose(life.curves["cdf"], expected, rtol=1e-11, atol=1e-12)
        self.assertFalse(life.metadata["full_mean_reported"])

    def test_nonpositive_drift_retains_defective_lifetime_mass(self):
        result = manual_result(eta=-0.1, **{"lambda": 2.0})
        times = np.r_[0.0, np.geomspace(1e-4, 1e6, 400)]
        life = assess_reliability(result, times, 1.0, probabilities=[0.5, 0.9])
        self.assertAlmostEqual(life.curves["cdf"].iloc[-1], np.exp(-0.4), places=8)
        self.assertTrue(np.isnan(life.quantiles.loc[0.9]))
        self.assertGreater(life.metadata["tail_mass_at_horizon"], 0.3)

    def test_gamma_and_igp_threshold_probabilities(self):
        times = np.linspace(0.0, 10.0, 201)
        for family in ["GP", "IGP"]:
            row = manual_result(family, eta=0.6, **{"lambda": 4.0})
            actual = assess_reliability(row, times, 2.0).curves["cdf"].to_numpy()
            expected = np.zeros_like(times)
            if family == "GP":
                expected[1:] = gamma.sf(2.0, a=4.0 * times[1:], scale=0.6 / 4.0)
            else:
                expected[1:] = invgauss.sf(
                    2.0, mu=0.6 / (4.0 * times[1:]), scale=4.0 * times[1:] ** 2
                )
            assert_allclose(actual, expected, atol=1e-12)

    def test_monte_carlo_uses_all_paths_and_matches_monotone_component(self):
        row = manual_result(
            "WHDP",
            delta_WP=0.0,
            delta_GP=1.0,
            delta_IGP=0.0,
            eta_WP=np.nan,
            lambda_WP=np.nan,
            eta_GP=0.8,
            lambda_GP=4.0,
            eta_IGP=0.8,
            lambda_IGP=4.0,
        )
        times = np.linspace(0.0, 2.0, 9)
        kwargs = dict(
            threshold=2.0,
            method="monte_carlo",
            n_paths=12000,
            step_size=0.25,
            seed=918,
            interpolate_crossing=False,
        )
        first = assess_reliability(row, times, **kwargs)
        second = assess_reliability(row, times, **kwargs)
        assert_allclose(first.curves["cdf"], second.curves["cdf"])
        self.assertAlmostEqual(
            first.curves["cdf"].iloc[-1], first.metadata["n_failed"] / 12000
        )
        self.assertGreater(first.metadata["n_censored"], 0)
        expected = np.zeros_like(times)
        expected[1:] = gamma.sf(2.0, a=4.0 * times[1:], scale=0.8 / 4.0)
        assert_allclose(first.curves["cdf"], expected, atol=0.025)
        self.assertTrue(np.isnan(first.quantiles.loc[0.9]))
        with self.assertRaises(ValueError):
            assess_reliability(row, times, max_steps=1, **kwargs)


if __name__ == "__main__":
    unittest.main()
