# Manuscript and package alignment

Version 0.2.1 updates TEDP random-effect estimation using the author's supplied
`V2-D-04-TEDP_parameter_estimation.py`. The package distribution is
`degradkit-core`, its import namespace is `degradkit`, and the manuscript name
is DegradKit. The process identifier used in calls remains `"TEDP"`.

## Organization and public names

| Main article | Package responsibility | Public interface |
| --- | --- | --- |
| Section 3.1 Data preparation and diagnosis | `data.py`, `recommendation/diagnosis.py` | `prepare_data`, `diagnose_data` |
| Section 3.2 LLM-guided candidate recommendation | `recommendation/` | `recommend_models`, `RecommendationAgent`, `RecommendationConfig`, `DeepSeekClient` |
| Section 3.3 Stochastic degradation model library | `models/` | `increment_logpdf`, `increment_cdf` from `degradkit.models` |
| Section 3.4 Parameter estimation and statistical validation | `inference/`, `comparison.py`, `diagnostics.py` | `fit_model`, `compare_models`, `diagnose_fit` |
| Section 3.5 Reliability assessment and lifetime inference | `reliability/` | `assess_reliability` |

Shared results remain in `results.py`: `DegradationData` is defined in
`data.py`; `FitResult`, `DiagnosticResult`, `ReliabilityResult`,
`RecommendationResult` and `ModelCandidate` retain their existing names.
Internal `inference/tweedie.py` implements the TEDP; the file name does not
introduce an additional public process family.

## TEDP estimation and manuscript notation

| Manuscript quantity | Package field |
| --- | --- |
| eta, mean degradation rate or mean random effect location | `eta` |
| lambda, precision or variance-control random effect location | `lambda` |
| rho, variance power | `rho` |
| d, nonlinear time parameter | `d` |
| eta random effect coefficient of variation | `cv_eta` |
| lambda random effect coefficient of variation | `cv_lambda` |

For a positive-truncated normal effect, the location and CV continue to
parameterize the underlying normal distribution, as documented in the core.

The fixed-effect TEDP uses rho profiling and optional joint refinement.
Its fitted rho supplies the initial value for each random-effect configuration.

| `random_effect` | Population-moment step | Numerical conditional step | Linear K | Power or exponential K |
| --- | --- | --- | ---: | ---: |
| `"none"` | Not applicable | Fixed-effect profile and refinement | 3 | 4 |
| `"eta"` | eta location and CV | rho, lambda, and nonlinear d | 4 | 5 |
| `"lambda"` | lambda location and CV | rho, eta, and nonlinear d | 4 | 5 |
| `"both"` | Both locations and CVs | rho and nonlinear d | 5 | 6 |

For `time_form="linear"`, d is fixed at 1 and is not counted as an estimated
parameter. The rho update is active for linear, power and exponential random
effects. The source method is named `em_both_m_step_rho_d` because both
structural parameters are updated.

Every configuration estimates its own rho. Estimates can coincide numerically;
the code does not impose differences between configurations.

The same final rho is retained in `FitResult.parameters`,
`FitResult.estimates` and `FitResult.history`. Diagnostics and lifetime
assessment consume that fitted result. The metadata entry
`rho_estimation_scope="joint_random_effect_iteration"` identifies a TEDP
random-effect fit. The former metadata describing rho as counted from a fixed
initial fit has been removed.

## Manuscript boundaries

The updated rho step corresponds to the structural-parameter update in main
Algorithm 1 and the random-effect configuration comparisons. This code change
does not independently reproduce the published LED or battery parameter tables;
those require their actual observation files and numerical settings.

The source posterior-moment algorithm and positive-increment saddlepoint
likelihood are retained. The core documents these as EM-style numerical
iterations. Re-estimating rho does not itself establish an exact EM M step for
every random-effect distribution, nor resolve other modeling or numerical
questions identified in the manuscript review.

## Run

```python
fit = fit_model(
    data, "TEDP", time_form="power", random_effect="both",
    eta_dist="lognormal", lambda_dist="normal",
)
print(fit.parameters["rho"])
print(fit.history[["iter", "rho", "d", "loglik"]])
```

`examples/tedp_random_effects.py` demonstrates the four configurations on the
small synthetic CSV shipped with the package. `tests/test_tedp_joint_rho.py`
checks active rho updates, linear and nonlinear parameter counts, final unit
marginal likelihood, and propagation to diagnostics and lifetime calculations.

