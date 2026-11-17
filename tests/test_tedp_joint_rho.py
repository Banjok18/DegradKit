"""Regression checks for TEDP random effects that estimate the variance index."""
import copy
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from scipy.special import logsumexp
from scipy.stats import norm

from degradkit import prepare_data, fit_model, diagnose_fit, assess_reliability
from degradkit.inference.options import default_options
from degradkit.models.distributions import increment_logpdf, population_nodes, operational_time


def fixture():
    frame = pd.read_csv(Path(__file__).resolve().parents[1] / "examples/degradation.csv")
    return prepare_data(frame)


def controls():
    return {
        "n_restarts": 1,
        "maxiter": 80,
        "em_max_iter": 4,
        "quadrature_nodes_1d": 5,
        "quadrature_nodes_2d": 3,
        # Start at an interior profile grid point so the regression can observe
        # a genuine update even when the unrestricted fixed-effect fit is at a bound.
        "rho_estimation": {
            "rho_grid": [2.2, 2.8],
            "joint_refine_after_profile": False,
        },
    }


class TestTEDPJointRho(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.fits = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for form in ("linear", "power", "exp"):
                for effect in ("none", "eta", "lambda", "both"):
                    cls.fits[form, effect] = fit_model(
                        cls.data, "TEDP", time_form=form, random_effect=effect,
                        options=controls(),
                    )

    def test_each_random_effect_fit_updates_rho_after_initialization(self):
        for form in ("linear", "power", "exp"):
            initial = self.fits[form, "none"].parameters["rho"]
            for effect in ("eta", "lambda", "both"):
                with self.subTest(form=form, effect=effect):
                    result = self.fits[form, effect]
                    rho = result.history["rho"].to_numpy()
                    self.assertTrue(np.isfinite(rho).all())
                    self.assertGreater(np.max(np.abs(rho - initial)), 1e-5)
                    self.assertEqual(result.parameters["rho"], float(rho[-1]))
                    low, high = result.settings["rho_bounds"]
                    self.assertTrue(((rho > low) & (rho < high)).all())

    def test_counts_and_linear_time_parameter(self):
        for (form, effect), result in self.fits.items():
            with self.subTest(form=form, effect=effect):
                expected = 3 + (form != "linear") + {
                    "none": 0, "eta": 1, "lambda": 1, "both": 2
                }[effect]
                self.assertEqual(result.estimates["k"], expected)
                self.assertEqual(result.estimates["source_k"], expected)
                if form == "linear":
                    self.assertEqual(result.parameters["d"], 1.0)
                    if not result.history.empty:
                        assert_allclose(result.history["d"], 1.0, atol=0, rtol=0)

    def test_returned_likelihood_matches_final_parameters(self):
        # Reconstruct the unit marginal likelihood from public increment densities.
        for effect in ("eta", "lambda", "both"):
            with self.subTest(effect=effect):
                result = self.fits["power", effect]
                row = result.estimates
                nodes = list(population_nodes(result))
                actual = 0.0
                for _, group in self.data.increments.groupby("unit", sort=False):
                    delta = operational_time(group["time"], form="power", d=row["d"])
                    delta -= operational_time(group["previous_time"], form="power", d=row["d"])
                    terms = [
                        np.log(weight + 1e-12) + np.sum(increment_logpdf(
                            "TEDP", group["increment"].to_numpy(), delta,
                            {"eta": eta, "lambda": lam, "rho": row["rho"]},
                        ))
                        for eta, lam, weight in nodes
                    ]
                    actual += logsumexp(terms)
                self.assertAlmostEqual(result.loglik, actual, places=7)

    def test_history_metadata_and_setting_describe_joint_estimation(self):
        self.assertIs(default_options("TEDP")["rho_estimation"]["fix_rho_in_random_effect_models"], False)
        for effect in ("eta", "lambda", "both"):
            result = self.fits["power", effect]
            self.assertEqual(result.metadata["rho_estimation_scope"], "joint_random_effect_iteration")
            self.assertTrue(result.metadata["rho_estimated"])
            self.assertNotIn("rho_counted_from_initial_TEDP_fit", result.metadata)
            self.assertEqual(set(result.history["case"]), {result.estimates["case"]})
            for key in ("rho", "eta", "lambda", "d"):
                self.assertEqual(result.estimates[key], result.history.iloc[-1][key])

    def test_fixed_rho_option_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "update rho jointly"):
            fit_model(self.data, "TEDP", random_effect="eta", options={
                "rho_estimation": {"fix_rho_in_random_effect_models": True},
            })

    def test_lifetime_uses_the_fitted_random_effect_rho(self):
        result = self.fits["power", "eta"]
        times = np.linspace(0, 30, 101)
        tau = operational_time(times[1:], form=result.time_form, d=result.parameters["d"])
        expected = np.zeros_like(times)
        for eta, lam, weight in population_nodes(result):
            expected[1:] += weight * norm.cdf(np.sqrt(lam / eta**result.parameters["rho"]) * (
                eta * np.sqrt(tau) - 5 / np.sqrt(tau)
            ))
        actual = assess_reliability(result, times, 5)
        assert_allclose(actual.curves["cdf"], expected, atol=1e-12, rtol=1e-12)

    def test_diagnostics_use_final_rho_and_do_not_change_the_fit(self):
        result = self.fits["power", "eta"]
        saved = copy.deepcopy(result.estimates)
        first = diagnose_fit(self.data, result, cdf_grid_size=512)
        alternative = copy.deepcopy(result)
        alternative.estimates["rho"] = 3.0
        second = diagnose_fit(self.data, alternative, cdf_grid_size=512)
        self.assertTrue(np.isfinite(first.values["pit"]).all())
        self.assertFalse(np.allclose(first.values["pit"], second.values["pit"], atol=1e-5))
        self.assertEqual(result.estimates, saved)


if __name__ == "__main__":
    unittest.main()

