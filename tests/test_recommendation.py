import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from degradkit import (
    DeepSeekClient, LLMProviderError, RecommendationAgent, RecommendationConfig,
    diagnose_data, fit_model, prepare_data, recommend_models,
)
from degradkit.recommendation._rule_engine import RuleEngine
from degradkit.recommendation.api import recommendation_payload
from degradkit.recommendation.config import CASES, MODELS
from degradkit.recommendation.literature import search_physical_literature

try:
    import httpx
except ImportError:
    httpx = None


def fixture(signed=False, units=3, observations=7):
    rows = []
    for unit in range(units):
        value = 0.0
        for index in range(1, observations + 1):
            step = (-0.2 if index % 2 == 0 else 0.5) if signed else 0.2 + 0.03 * index + 0.015 * unit
            value += step
            rows.append((f"specimen-{unit}", float(index), value))
    return prepare_data(pd.DataFrame(rows, columns=["unit", "time", "degradation"]))


def response(score=80):
    return {
        "baseline_model_recommendation": [
            {"model": model, "score": score, "priority": "medium", "reasons": ["Check the supplied increment evidence."]}
            for model in MODELS
        ],
        "recommended_estimation_cases": list(CASES),
        "time_form_recommendation": {"recommended_time_forms": ["linear", "power", "exp"]},
        "integrated_recommendation_summary": "Validate candidate models after estimation.",
        "uncertainty": ["Mechanism is unconfirmed."], "warnings": [],
    }


class FakeProvider:
    def __init__(self, value=None, dialog=None, fail=False):
        self.value = response() if value is None else value
        self.dialog_value = dialog
        self.fail = fail
        self.payloads = []

    def recommend(self, payload):
        self.payloads.append(copy.deepcopy(payload))
        if self.fail:
            raise LLMProviderError("Unavailable test provider.")
        return copy.deepcopy(self.value)

    def dialog(self, payload):
        self.payloads.append(copy.deepcopy(payload))
        return copy.deepcopy(self.dialog_value)


class TestRecommendationEvidence(unittest.TestCase):
    def test_diagnosis_retains_the_initial_known_baseline_interval(self):
        data = fixture(signed=True)
        diagnosis = diagnose_data(data)
        self.assertEqual(diagnosis["feature_summary"]["n_increments_total"], data.n_increments)
        self.assertAlmostEqual(diagnosis["feature_summary"]["negative_increment_ratio"], 3 / 7)
        self.assertEqual(diagnosis["unit_summary"]["n_increments"].tolist(), [7, 7, 7])

    def test_irregular_decreasing_data_use_the_existing_preparation_contract(self):
        frame = pd.DataFrame({"u": ["a", "a", "a", "b", "b"], "t": [4, 0, 1, 3, 0], "x": [7, 10, 9, 6, 8]})
        data = prepare_data(frame, unit="u", time="t", value="x", direction="decreasing", baseline={"a": 10, "b": 8})
        diagnosis = diagnose_data(data)
        self.assertEqual(diagnosis["feature_summary"]["n_increments_total"], 3)
        self.assertAlmostEqual(diagnosis["feature_summary"]["increment_mean"], 5 / 3)

    def test_frozen_coefficient_scores_have_independent_reference_values(self):
        diagnosis = {
            "feature_summary": {
                "negative_increment_ratio": 0.0, "negative_magnitude_ratio": 0.0,
                "monotone_unit_ratio": 1.0, "increment_skewness": 1.2,
                "increment_kurtosis_excess": 4.0, "increment_outlier_ratio_iqr": 0.12,
                "unit_slope_cv": 0.6, "unit_increment_mean_cv": 0.4,
                "unit_increment_std_cv": 0.65, "n_units": 20, "n_increments_total": 200,
            },
            "nonlinear_time_precheck": {"nonlinearity_score": 0.06, "best_time_form_precheck": "power"},
        }
        config = RecommendationConfig().validated()
        result = RuleEngine().build_rule_recommendation(config.rule_input(), diagnosis)
        expected = {"WP": 0.0, "GP": 49.489, "IGP": 69.354, "TEDP": 85.228, "WHDP": 97.240}
        self.assertEqual({row["model"]: row["score"] for row in result["baseline_model_recommendation"]}, expected)
        self.assertEqual(result["evidence_scores"]["variance_power_flexibility_evidence_score"], 68.0)

    def test_profile_and_configuration_are_isolated_between_calls(self):
        data = fixture()
        first = recommend_models(data)
        first.metadata["configuration"]["score_profile"]["coefficients"]["WP"]["base"] = -900
        second = recommend_models(data)
        self.assertEqual(second.metadata["configuration"]["score_profile"]["coefficients"]["WP"]["base"], 20)

    def test_invalid_profile_sign_and_nonfinite_configuration_fail(self):
        config = RecommendationConfig().validated()
        config.score_profile["coefficients"]["WP"]["monotone_penalty"] = 1
        with self.assertRaises(ValueError):
            recommend_models(fixture(), config=config)
        for value in [True, float("nan"), -1, 2]:
            with self.assertRaises(ValueError):
                recommend_models(fixture(), config=RecommendationConfig(rule_weight=value))

    def test_provider_payload_does_not_include_raw_units_rules_or_fits(self):
        data = fixture()
        provider = FakeProvider()
        recommend_models(data, {"object_name": "Battery", "degradation_measure": "capacity loss"}, mode="online", client=provider)
        encoded = json.dumps(provider.payloads[0], allow_nan=False)
        for forbidden in ["specimen-", "baseline_model_recommendation", "rule_score", "score_profile", "AICc", "loglik", "raw_trajectories"]:
            self.assertNotIn(forbidden, encoded)
        self.assertIn("nonlinear_time_precheck", encoded)

    def test_mutated_data_fail_before_any_online_call(self):
        data = fixture()
        data.increments.loc[0, "increment"] = -900
        provider = FakeProvider()
        with self.assertRaises(ValueError):
            recommend_models(data, mode="online", client=provider)
        self.assertEqual(provider.payloads, [])


class TestRecommendationFusion(unittest.TestCase):
    def test_source_rounding_at_a_three_decimal_half_boundary(self):
        data = fixture()
        rule = recommend_models(data).rule_recommendation
        for row in rule["baseline_model_recommendation"]:
            if row["model"] == "IGP":
                row["score"] = 45.975
        raw = response()
        next(row for row in raw["baseline_model_recommendation"] if row["model"] == "IGP")["score"] = 75
        with patch("degradkit.recommendation.api.RuleEngine.build_rule_recommendation", return_value=rule):
            result = recommend_models(data, mode="replay", llm_response=raw)
        self.assertEqual(result.metadata["fusion_weights"]["llm"], 0.3)
        self.assertEqual(result.ranking.set_index("model").loc["IGP", "score"], 54.682)

    def test_penalty_and_fusion_are_applied_once_and_raw_scores_are_retained(self):
        data = fixture(signed=True)
        result = recommend_models(data, mode="replay", llm_response=response())
        for row in result.ranking.to_dict("records"):
            adjusted = 50 if row["model"] in {"GP", "IGP"} else 80
            self.assertEqual(row["llm_raw_score"], 80)
            self.assertEqual(row["llm_score"], adjusted)
            self.assertAlmostEqual(row["unrounded_score"], 0.7 * row["rule_score"] + 0.3 * adjusted)
        with self.assertRaises(ValueError):
            recommend_models(data, mode="replay", llm_response=result.llm_recommendation)

    def test_saved_raw_response_replays_with_the_same_scores_and_configuration(self):
        data = fixture(signed=True)
        result = recommend_models(data, mode="replay", llm_response=response())
        record = result.to_dict()
        replay = recommend_models(
            data, mode="replay", llm_response=record["raw_llm_response"],
            config=RecommendationConfig(**record["metadata"]["configuration"]),
        )
        self.assertEqual(result.ranking["score"].tolist(), replay.ranking["score"].tolist())
        self.assertEqual(result.candidates, replay.candidates)

    def test_saved_response_does_not_replay_on_a_different_dataset(self):
        result = recommend_models(fixture(), mode="replay", llm_response=response())
        with self.assertRaises(ValueError):
            recommend_models(fixture(signed=True), mode="replay", llm_response=result.raw_llm_response())

    def test_positive_support_is_checked_separately_from_model_score(self):
        data = fixture(signed=True)
        result = recommend_models(data, mode="replay", llm_response=response(100))
        unsupported = result.ranking.set_index("model").loc[["GP", "IGP", "TEDP"]]
        self.assertFalse(unsupported["admissible"].any())
        self.assertTrue(all(item.model in {"WP", "WHDP"} for item in result.candidates))
        self.assertEqual(data.n_increments, 21)

    def test_zero_and_tiny_negative_increments_are_not_silently_removed(self):
        frame = pd.DataFrame({"unit": ["a"] * 4, "time": [0, 1, 2, 3], "degradation": [0, 1, 1, 1 - 1e-12]})
        result = recommend_models(prepare_data(frame), config=RecommendationConfig(candidate_model_scope="all"))
        self.assertFalse(result.ranking.set_index("model").loc["GP", "admissible"])
        self.assertTrue(all(item.model in {"WP", "WHDP"} for item in result.candidates))

    def test_all_scenarios_map_to_fit_arguments_and_whdp_has_no_random_effects(self):
        result = recommend_models(fixture(), mode="replay", llm_response=response(), config=RecommendationConfig(candidate_model_scope="all"))
        gp = {(item.time_form, item.random_effect) for item in result.candidates if item.model == "GP"}
        self.assertEqual(gp, {(form, effect) for form in ["linear", "power", "exp"] for effect in ["none", "eta", "lambda", "both"]})
        self.assertTrue(all(item.random_effect == "none" for item in result.candidates if item.model == "WHDP"))
        for candidate in result.candidates:
            self.assertLessEqual(set(candidate.to_fit_kwargs()), {"model", "time_form", "random_effect", "eta_dist", "lambda_dist"})

    def test_recommended_candidate_executes_the_existing_fitting_engine(self):
        data = fixture()
        result = recommend_models(data, config=RecommendationConfig(candidate_model_scope="all", candidate_random_effect_scope="none"))
        candidate = next(item for item in result.candidates if item.model == "GP" and item.time_form == "linear")
        fitted = fit_model(data, **candidate.to_fit_kwargs(), options={"n_restarts": 1, "maxiter": 80})
        self.assertEqual(fitted.data_signature, result.data_signature)
        self.assertTrue(np.isfinite(fitted.loglik))

    def test_single_unit_and_short_whdp_trajectories_export_only_eligible_cases(self):
        result = recommend_models(fixture(units=1, observations=3), mode="replay", llm_response=response())
        self.assertTrue(all(item.random_effect == "none" for item in result.candidates))
        self.assertTrue(all(item.time_form == "linear" for item in result.candidates if item.model == "WHDP"))
        self.assertTrue(result.metadata["candidate_plan"]["excluded_configurations"])

    def test_explicit_no_random_effect_preference_is_respected(self):
        result = recommend_models(fixture(), mode="replay", llm_response=response(), config=RecommendationConfig(candidate_random_effect_scope="none"))
        self.assertTrue(all(item.random_effect == "none" for item in result.candidates))

    def test_invalid_scores_missing_or_duplicate_models_are_rejected(self):
        for score in [True, float("nan"), float("inf"), -1, 101, "80"]:
            value = response()
            value["baseline_model_recommendation"][0]["score"] = score
            with self.assertRaises(ValueError):
                recommend_models(fixture(), mode="replay", llm_response=value)
        for replacement in ["GP", "UNKNOWN"]:
            value = response()
            value["baseline_model_recommendation"][0]["model"] = replacement
            with self.assertRaises(ValueError):
                recommend_models(fixture(), mode="replay", llm_response=value)

    def test_unsupported_configurations_are_excluded_with_a_record(self):
        value = response()
        value["recommended_estimation_cases"].append("unsupported_case")
        value["time_form_recommendation"]["recommended_time_forms"].append("logarithmic")
        value["random_effect_recommendation"] = {"eta": {"default_distribution": "unsupported"}}
        result = recommend_models(fixture(), mode="replay", llm_response=value)
        self.assertEqual(len(result.llm_recommendation["validation_notes"]), 3)

    def test_online_failures_raise_or_use_an_explicit_recorded_fallback(self):
        data = fixture()
        with self.assertRaises(LLMProviderError):
            recommend_models(data, mode="online", client=FakeProvider(fail=True))
        fallback = recommend_models(data, mode="online", client=FakeProvider(fail=True), fallback=True)
        rules = recommend_models(data)
        self.assertFalse(fallback.metadata["llm_used"])
        self.assertEqual(fallback.metadata["decision_source"], "rule_fallback")
        self.assertTrue(fallback.metadata["fallback_reason"])
        self.assertEqual(fallback.ranking["score"].tolist(), rules.ranking["score"].tolist())
        self.assertIsNone(fallback.llm_recommendation)

    def test_unknown_literature_citations_are_rejected(self):
        value = response()
        value["physical_basis"] = "A mechanism was established in [S99]."
        with self.assertRaises(ValueError):
            recommend_models(fixture(), mode="replay", llm_response=value)

    def test_record_is_strict_json_and_drops_unrecognized_secret_fields(self):
        value = response()
        value["api_key"] = "private-value"
        value["_provider"] = {"name": "test", "api_key": "private-value"}
        result = recommend_models(fixture(), mode="replay", llm_response=value)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "recommendation.json"
            result.save(path)
            text = path.read_text()
            self.assertNotIn("private-value", text)
            json.loads(text, parse_constant=lambda _: self.fail("Nonfinite JSON"))


class TestRecommendationAgent(unittest.TestCase):
    def test_context_corrections_withdrawals_and_hypotheses_remain_separate(self):
        provider = FakeProvider(dialog={
            "assistant_message": "The indicator is recorded; the mechanism remains a hypothesis.",
            "ready_for_recommendation": True, "clear_context_fields": ["failure_threshold"],
            "object_context_patch": {"object_name": "Battery", "degradation_measure": "capacity loss", "hypotheses": ["Possible loss of active material."]},
        })
        agent = RecommendationAgent(fixture(), client=provider, context={"failure_threshold": 1.0})
        reply = agent.reply("These are battery capacity-loss observations. Clear the threshold.")
        self.assertTrue(reply["ready_for_recommendation"])
        self.assertNotIn("failure_threshold", agent.context)
        self.assertNotIn("known_mechanism", agent.context)
        self.assertEqual(len(agent.context["hypotheses"]), 1)
        result = agent.recommend(mode="replay", llm_response=response())
        self.assertEqual(len(result.metadata["dialogue_history"]), 2)
        self.assertNotIn("score_profile", json.dumps(provider.payloads[0]))

    def test_invalid_dialogue_is_transactional_and_no_scripted_reply_is_substituted(self):
        provider = FakeProvider(dialog={"assistant_message": "", "ready_for_recommendation": True})
        agent = RecommendationAgent(fixture(), client=provider)
        before = agent.state()
        with self.assertRaises(ValueError):
            agent.reply("Please clarify the mechanism.")
        self.assertEqual(agent.state(), before)

    def test_ready_requires_object_and_indicator_but_not_mechanism_or_threshold(self):
        provider = FakeProvider(dialog={"assistant_message": "Please identify the indicator.", "ready_for_recommendation": True, "object_context_patch": {"object_name": "Battery"}})
        agent = RecommendationAgent(fixture(), client=provider)
        self.assertFalse(agent.reply("Battery data.")["ready_for_recommendation"])
        agent.update_context({"degradation_measure": "capacity loss"})
        self.assertTrue(agent.recommend().metadata["llm_used"])


@unittest.skipIf(httpx is None, "Install the llm extra to test HTTP transports.")
class TestLLMTransports(unittest.TestCase):
    def test_online_tool_roundtrip_with_correct_temperatures_and_no_rule_leakage(self):
        requests, queries = [], []
        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "lookup-1", "type": "function", "function": {"name": "search_physical_literature", "arguments": '{"query":"battery capacity fade"}'}}]}}]})
            value = response()
            value["physical_basis"] = "Only a title-level mechanism clue is available [S1]."
            return httpx.Response(200, json={"model": "test-provider-model", "usage": {"total_tokens": 12}, "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]})
        def search(query):
            queries.append(query)
            return {"query": query, "status": "succeeded", "sources": [{"id": "S1", "title": "A test title", "url": "https://doi.org/10.1234/test", "abstract": "", "evidence_scope": "title_only"}]}
        with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
            client = DeepSeekClient(api_key="private-value", http_client=transport, literature_search=search)
            result = recommend_models(fixture(), mode="online", client=client)
            self.assertNotIn("private-value", repr(client))
        self.assertEqual(queries, ["battery capacity fade"])
        self.assertEqual([item["temperature"] for item in requests], [0.2, 0.2])
        self.assertEqual(requests[0]["thinking"], {"type": "disabled"})
        self.assertEqual(requests[1]["tool_choice"], "none")
        self.assertEqual(result.llm_recommendation["_provider"]["model"], "test-provider-model")
        self.assertNotIn("private-value", json.dumps(result.to_dict()))

    def test_json_only_recommendation_still_uses_recommendation_temperature(self):
        bodies = []
        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(response())}}]})
        with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
            client = DeepSeekClient(api_key="test", research=False, http_client=transport)
            recommend_models(fixture(), mode="online", client=client)
            self.assertEqual(bodies[0]["temperature"], 0.2)
            client.dialog({"latest_user_message": "Hello"})
            self.assertEqual(bodies[1]["temperature"], 0.35)

    def test_missing_key_incomplete_response_and_invalid_json_fail(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMProviderError):
                DeepSeekClient.from_env().recommend({})
        for reason, content in [("length", "{}"), ("stop", "[]"), ("stop", '{"x":NaN}')]:
            def handler(request):
                return httpx.Response(200, json={"choices": [{"finish_reason": reason, "message": {"content": content}}]})
            with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
                with self.assertRaises(LLMProviderError):
                    DeepSeekClient(api_key="test", research=False, http_client=transport).recommend({})

    def test_crossref_deduplicates_sources_and_distinguishes_title_only_evidence(self):
        def handler(request):
            self.assertEqual(request.url.params["rows"], "4")
            return httpx.Response(200, json={"message": {"items": [
                {"DOI": "10.1/a", "title": ["A title"]},
                {"DOI": "10.1/a", "title": ["Duplicate"]},
                {"DOI": "10.1/b", "title": ["Another title"], "abstract": "<p>A &amp; B.</p>"},
            ]}})
        with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
            result = search_physical_literature("battery degradation", http_client=transport)
        self.assertEqual(len(result["sources"]), 2)
        self.assertEqual(result["sources"][0]["evidence_scope"], "title_only")
        self.assertEqual(result["sources"][1]["abstract"], "A & B.")
        self.assertEqual(result["sources"][1]["evidence_scope"], "abstract")


if __name__ == "__main__":
    unittest.main()
