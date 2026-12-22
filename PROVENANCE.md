# Algorithm provenance and scope

The numerical implementations are derived from the author's supplied DegradKit
V2 research scripts. The original archive is left unchanged.

| Source script identifier | Retained numerical content | Destination |
| --- | --- | --- |
| `V2-D-01-WP_parameter_estimation.py` | WP log density, closed-form linear estimates, nonlinear optimization, random-effect iterations | `inference/wiener.py`, `inference/base.py` |
| `V2-D-02-GP_parameter_estimation.py` | GP likelihood, nonlinear estimation, random-effect iterations | `inference/gamma.py` |
| `V2-D-03-IGP_parameter_estimation.py` | IGP likelihood, nonlinear estimation, random-effect iterations | `inference/inverse_gaussian.py` |
| `V2-D-04-TEDP_parameter_estimation.py` (joint-rho random-effect updates) and fixed-effect profiling routines | Fixed-effect rho profiling/refinement, saddlepoint density, and random-effect iterations that re-estimate rho | `inference/tweedie.py` |
| `V2-D-05-WHDP_parameter_estimation.py` | Profile-SSE time parameter, component likelihoods, Dirichlet weight update and MAP-EM | `inference/hybrid.py` |
| `V2-C-01-information_criteria_collection.py` | Information-criterion ranking and delta scores | `comparison.py` |
| `V2-C-02-PP, QQ_fixed_unified.py` | PIT construction and numerical P-P/Q-Q discrepancies | `models/distributions.py`, `diagnostics.py` |
| `V2-E-01/02/03` reliability scripts | WP first-passage, GP/IGP threshold probabilities, random-effect averaging | `reliability/assessment.py` |
| `V2-E-04` and non-MCS `V2-E-05` | TEDP and WHDP reference normal approximations | `reliability/assessment.py` |
| `V2-E-05-WHDP_reliability_assessment_MCS.py` | Per-step component sampling, first crossing, inverse time transformation, total-path CDF denominator | `reliability/monte_carlo.py` |
| `V2-A-01` simulation script | Sampling kernels and simulation without plotting or persistence | `tools/generate_data.py` |

Version 0.2.1 adapts the random-effect functions from the author-supplied
`V2-D-04-TEDP_parameter_estimation.py` supplied on November 17, 2026. These functions
jointly update rho in the rate, precision and joint random-effect configurations.
Fixed-effect profiling/refinement is retained as the initialization stage.
The unified diagnostic variant is retained. Version 0.2.0 introduced the
separately supplied recommendation core; its historical integration notes below
describe that release.

The following interface and numerical bookkeeping changes are explicit:

- English file names, table columns, messages, and concise documentation replace
  the original mixed-language script interface.
- Shared routines are consolidated. Per-fit configuration replaces mutable
  global settings. The restart seed is honored by the common engine.
- Input is supplied directly as observations; no generated-data folder, latest
  result folder, Excel engine, or saved run metadata is required.
- Duplicate/nonfinite observations and unsupported increments cause errors;
  positive-increment models no longer silently remove observations.
- Parameter counts depend on the fitted time scale. A linear random-effect fit
  does not count a free time parameter. TEDP random-effect fits re-estimate rho
  and count it once: 4/4/5 parameters for linear eta/lambda/both effects and
  5/5/6 for nonlinear eta/lambda/both effects. `source_k` records the
  time-scale-aware count returned by the adapted numerical engine.
- WHDP nonlinear profiling fails explicitly when there are insufficient
  trajectory points, instead of silently replacing the estimate by a default.
- TEDP diagnostic integration uses a logarithmic positive grid and a tail check
  before normalization; it remains an approximate continuous positive CDF.
- Random-effect diagnostics marginalize over the fitted effect distribution
  instead of substituting only its reported location.
- The WHDP reference normal approximation requires positive active drifts.
  For a nonpositive WP drift, automatic reliability assessment uses the
  supplied pathwise method instead of silently clipping the drift.
- Reliability returns a finite-horizon restricted mean, unreachable quantiles
  as missing values, and method metadata. It does not relabel a truncated
  survival integral as an unrestricted mean lifetime.

No plotting, filesystem pipeline orchestration, hard-coded local paths,
credentials, or web deployment files are included. See [LICENSE](LICENSE)
for the terms of this distribution. The historical 0.2.1 validation
records describe the numerical baseline before the licensing change.

During reorganization, the fitted parameters and log likelihoods were checked
against the supplied numerical routines for all five process families under
linear and power time scales. All ten configurations matched. The 22 automated
tests additionally cover distribution parameterizations, random-effect
integration, each time scale, all effect locations and distribution families,
input integrity, model comparability, and finite-horizon reliability bookkeeping.

## Recommendation integration in version 0.2.0

The current `llm_recommendation_core.zip` is authoritative for recommendation.
Its runtime backend overrides some script-level intermediate outputs; the final
service's independent-evidence validation and fusion are therefore retained.

| Supplied source | Retained core | Destination |
| --- | --- | --- |
| `V2-B-02-data_diagnosis_fixed_minimal.py` | Unit/panel features, shape statistics, heterogeneity, preliminary linear/power/exponential trend fits | `_diagnosis_engine.py`, `diagnosis.py` |
| `V2-B-03-rule_based_recommendation.py` | Piecewise evidence, process-specific coefficients, rate/precision suggestions and time-form recommendations | `_rule_engine.py` |
| Backend `algorithm/v2b/scoring.py` | Exact calibrated coefficients, profile version and coefficient validation | `profiles.py` |
| Backend `services/v2b_recommendation.py` | Complete five-model score validation, GP/IGP penalty, 0.7/0.3 score fusion, confirmed-context merging and candidate constraints | `schema.py`, `api.py`, `context.py`, `agent.py`, `candidates.py` |
| Backend `services/v2b_deepseek.py` | JSON requests, independent-evidence prompts, dialogue, two-request literature/recommendation flow, source temperatures | `client.py`, `prompts.py`, `agent.py` |
| Backend `services/physical_research.py` | Public Crossref title/abstract lookup and labeled evidence scope | `literature.py` |

Thirty-five diagnostic and rule functions were extracted into per-instance
engines. Their scientific calculations, threshold values and calibrated
coefficient values were retained. The source profile
`seven-case-calibration-20261012` describes seven training datasets and three
related held-out LED datasets. These descriptions and coefficients are supplied
metadata, not a new evaluation. Calibration-training code was not included in
the uploaded core and is not invented or rerun here.

The package adaptation makes the following changes explicit:

- English modules, prompts, messages and diagnostic column names replace the
  mixed-language script interface. Bilingual UI/language-switching logic is
  removed. Engineering dialogue and context corrections remain available.
- Mutable script globals become independent engine settings. NumPy error modes,
  warning filters and process arguments are not changed at import time.
- Data come from `prepare_data`; no dataset service, database, Excel engine,
  generated-data metadata, filesystem run folders or dynamic script loading is
  needed. The recommendation includes the same initial known-baseline interval
  used by the numerical core, instead of dropping each unit's first interval.
- Unspecified mechanistic priors remain unknown. The web adapter's implicit
  measurement-noise assumption is not added by the library. Only explicitly
  supplied structured priors contribute deterministic engineering evidence.
- The supplied calibrated scores are computed before online assessment. Compact
  diagnostics and neutral process definitions reach the LLM; rule scores,
  coefficients, raw unit trajectories and fitted results do not.
- The service's 30-point GP/IGP contradiction penalty at negative ratio 0.20 is
  applied once. Raw scores, adjusted scores and score components are recorded.
  The final threshold of 20 is applied consistently in rule and online modes;
  raw script rule-priority labels remain available in the rule record.
- Unsupported cases and time forms are recorded as excluded. Exported
  configurations additionally obey the numerical core's exact support checks,
  fixed-only WHDP restriction, unit counts and nonlinear profiling requirements.
  All eight source scenarios, including linear random effects, map directly to
  `fit_model`. Rule and LLM time forms are combined with fixed benchmarks.
- Web storage/manifests, report and Excel generation, placeholder LLM responses,
  duplicated script-level export corrections and deployment dependencies are
  removed. Explicit JSON record saving is retained for reproducibility.
- Provider errors raise. A separately requested rule-only fallback is labeled
  and does not multiply rule scores by 0.7 or substitute invented LLM scores.
- Saved records contain original scores, coefficient version, configuration and
  data signature for offline replay without applying a second conflict penalty.
  Keys are supplied through the environment or client, not stored in records.

During the version 0.2.0 recommendation integration, inference, distribution,
comparison, diagnostic and reliability implementations were unchanged. Version
0.2.1 subsequently updates the TEDP inference engine and its configuration,
metadata and documentation as described above. Validation includes the existing 22 tests and
29 recommendation/integration tests, with mocked provider and literature HTTP
responses. Live DeepSeek/Crossref service behavior and empirical recommendation
quality are not established by these offline tests.

Before packaging, the retained diagnosis, evidence, rule scores, effect/time
suggestions and final service fusion scores were compared directly with the
supplied original functions on positive, signed, irregular and zero-increment
panels using identical prepared intervals. All four comparisons matched,
including three-decimal fusion rounding at a half boundary.
