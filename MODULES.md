# Module map

| Module | Core responsibility | Main interface / result |
| --- | --- | --- |
| `degradkit.data` | Baseline conversion, observation ordering, adjacent increments, data identity | `prepare_data(...) -> DegradationData` |
| `degradkit.recommendation.diagnosis` | Unit and panel summaries, increment shape, heterogeneity and preliminary trend fits | `diagnose_data(data)` |
| `degradkit.recommendation._diagnosis_engine` | Extracted numerical diagnosis algorithms | Internal `DataDiagnoser` |
| `degradkit.recommendation._rule_engine` | Piecewise evidence, source process scoring, random-effect and time-form suggestions | Internal `RuleEngine` |
| `degradkit.recommendation.profiles` | Supplied calibrated coefficient profile and sign/bound validation | `validated_score_profile(...)` |
| `degradkit.recommendation.api` | Rule-only, online and replay workflows, one-time penalty and score fusion | `recommend_models(...) -> RecommendationResult` |
| `degradkit.recommendation.schema` | Five-family coverage, finite score bounds, allowed scenarios and actual literature source IDs | Internal `validate_llm_response` |
| `degradkit.recommendation.candidates` | Support constraints and mapping all eight scenarios to inference arguments | `ModelCandidate.to_fit_kwargs()` |
| `degradkit.recommendation.config` | Independent configuration and confirmed mechanistic priors | `RecommendationConfig` |
| `degradkit.recommendation.context` | Confirmed facts, separate hypotheses and explicit corrections | Internal context validation and merging |
| `degradkit.recommendation.agent` | Multi-turn context acquisition and recommendation with local state | `RecommendationAgent` |
| `degradkit.recommendation.client` | Optional JSON-based DeepSeek requests and one literature tool roundtrip | `DeepSeekClient`, `LLMProviderError` |
| `degradkit.recommendation.literature` | Crossref titles and available abstracts, source IDs and evidence scope | `search_physical_literature(...)` |
| `degradkit.recommendation.prompts` | English independent-evidence and engineering-dialogue instructions | Internal prompt constants |
| `degradkit.recommendation._utils` | Strict JSON serialization and small validation helpers | Internal functions |
| `degradkit.models` | Time transformations and increment log densities/CDFs for WP, GP, IGP, TEDP, WHDP | `operational_time`, `increment_logpdf`, `increment_cdf` |
| `degradkit.inference.api` | Configuration validation and dispatch to the fitting engines | `fit_model(...) -> FitResult` |
| `degradkit.inference.base` | Parameter transformations, quantile quadrature, numerical restarts | Internal `NumericalEngine` |
| `degradkit.inference.wiener` | Closed-form linear WP, nonlinear fitting, unit random effects | Internal `WienerEngine` |
| `degradkit.inference.gamma` | Gamma increment likelihood and random effects | Internal `GammaEngine` |
| `degradkit.inference.inverse_gaussian` | Inverse Gaussian increment likelihood and random effects | Internal `InverseGaussianEngine` |
| `degradkit.inference.tweedie` | Positive-increment saddlepoint TEDP, fixed-effect rho profiling/refinement and jointly estimated rho in random effects | Internal `TweedieEngine` |
| `degradkit.inference.hybrid` | Profiled nonlinear time scale and regularized WP/GP/IGP mixture MAP-EM | Internal `HybridEngine` |
| `degradkit.inference.options` | Independent copies of model-specific numerical defaults | `default_options(model)` |
| `degradkit.comparison` | AIC, BIC, AICc, delta scores and normalized IC weights on identical data | `information_criteria`, `compare_models` |
| `degradkit.diagnostics` | Increment PIT, P-P discrepancies, normal-score Q-Q discrepancies, descriptive KS statistics | `diagnose_fit(...) -> DiagnosticResult` |
| `degradkit.reliability.assessment` | Conditional/population lifetime curves, finite-horizon quantiles and restricted mean | `assess_reliability(...) -> ReliabilityResult` |
| `degradkit.reliability.monte_carlo` | Stepwise WHDP first crossings with uncrossed paths retained in the denominator | Internal `HybridFirstPassage` |
| `degradkit.results` | Typed containers shared between modules | `FitResult`, `DiagnosticResult`, `ReliabilityResult`, `RecommendationResult`, `ModelCandidate` |
| `tools/generate_data.py` | Optional simulation outside the installed package | `default_config`, `generate` |

## Public workflow

1. Prepare the observed longitudinal data with `prepare_data`.
2. Optionally call `recommend_models` in rules, online or replay mode. Review
   family scores, implementation admissibility and exported candidates.
3. Supply a candidate's `to_fit_kwargs()` or your own configuration to `fit_model`.
   Review its convergence flag and numerical history.
4. Compare fitted configurations on the same prepared observations with
   `compare_models` and examine their diagnostics with `diagnose_fit`.
5. Give a degradation failure threshold and time grid to `assess_reliability`.
   Read both the curves and the numerical-method metadata.

Numerical analysis and rule-only recommendation have no dependency on an online
service, graphical interface, plotting, or generated datasets. The optional
HTTPX dependency is loaded only for online transport or literature retrieval.

## Recommendation records and configuration

`RecommendationResult` contains `ranking`, `candidates`, `data_signature`,
`diagnosis`, `rule_recommendation`, `llm_recommendation`, `context`, and `metadata`.
`to_dict()` returns strict-JSON-compatible values; `save(path)` writes that record
only when called. `raw_llm_response()` restores original scores for replay.
Metadata includes the full scoring configuration, coefficient version,
unsupported configurations, explicit fallback status, and validation plan.

`RecommendationConfig` accepts `rule_weight`, `candidate_threshold`,
`negative_increment_threshold`, `conflict_penalty`, `candidate_model_scope`,
`candidate_random_effect_scope`, `mechanism_priors`, and `score_profile`.
Model scope is auto/all/monotone_only/nonmonotone_only. These are the source's
rule-priority presets, not hard process-family whitelists. Effect scope is
auto/none/eta_only/lambda_only/both/all. These scopes cannot override numerical
support requirements.

Confirmed `mechanism_priors` may use yes/no/unknown for
`possible_recovery_or_rebound`, `possible_measurement_noise`,
`possible_mixture_mechanism`, `unit_to_unit_rate_heterogeneity`, and
`unit_to_unit_volatility_heterogeneity`. `theoretical_monotonicity` is unknown,
monotone_accumulative, or nonmonotone_fluctuating. Unspecified priors stay unknown.

Engineering context keys are object_name, component, degradation_measure,
failure_direction, operating_environment, known_mechanism, failure_threshold,
user_priority, hypotheses, and unknown_information. The last two are lists of
strings and are kept separate from confirmed facts. A custom online client may
implement `recommend(payload) -> dict` and `dialog(payload) -> dict` in place of
`DeepSeekClient`.
