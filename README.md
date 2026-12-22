# DegradKit core

**Source available for noncommercial scientific research and paper
reproduction.** Commercial use requires a separate written license.
See the [research license](LICENSE) for the full terms.

Python algorithms for statistical diagnosis, LLM-guided model recommendation,
stochastic degradation modeling, random-effects inference, model comparison,
distributional diagnostics, and reliability assessment.

This repository reorganizes the author's research scripts into an installable
package. Numerical routines and recommendation share the same prepared data
and fitting interface. It contains no plotting code, web server, frontend, or
account credentials. The companion graphical application is
available at <https://degradkit1.top/>. This package runs independently of that
application; drop-in compatibility with the deployed backend is not claimed.

## License and scope

You may run, adapt and share this version for noncommercial research under
the [DegradKit Core Noncommercial Research License 1.0](LICENSE). Keep the
notice and license with copies and identify changes. You can publish your
own results, including in commercial journals. For commercial use such as
paid consulting or product development, contact
[Banjok18](https://github.com/Banjok18/DegradKit/issues) before use.

The web application is closed source. Its separate implementation, service
and brand assets are outside the core package license.
The [earlier MIT distribution of 0.2.1](https://github.com/Banjok18/DegradKit/blob/20d9bc0d5d76211a919d2233bc487c000222d645/LICENSE)
retains its original permissions. This change is prospective.

## Install

Python 3.10 or newer is required.

```bash
python -m pip install .
```

For development, use `python -m pip install -e .`.
Dependencies are NumPy, SciPy, and pandas. Numerical analysis, rule-only
recommendation, and saved-response replay require no API key or HTTP dependency.
Install the optional online client with:

```bash
python -m pip install ".[llm]"
```

The `llm` extra adds HTTPX. Package imports and offline operations do not import
HTTPX or contact an external service.

## Quick start

```python
import numpy as np
import pandas as pd
from degradkit import (
    prepare_data, fit_model, compare_models,
    diagnose_fit, assess_reliability,
)

frame = pd.read_csv("examples/degradation.csv")
data = prepare_data(frame)
wp = fit_model(data, "WP", time_form="power")
gp = fit_model(data, "GP", time_form="power")
ranking = compare_models([wp, gp], criterion="AICc")
checks = diagnose_fit(data, gp)
life = assess_reliability(
    gp, np.linspace(0.0, 100.0, 401), threshold=15.0
)
print(ranking)
print(checks.metrics)
print(life.quantiles)
```

## Model recommendation

Use the existing `DegradationData` object for both recommendation and inference:

```python
from degradkit import recommend_models, fit_model

recommendation = recommend_models(data, mode="rules")
print(recommendation.ranking[
    ["model", "score", "priority", "admissible", "included"]
])

candidate = next(
    item for item in recommendation.candidates
    if item.time_form == "linear" and item.random_effect == "none"
)
fit = fit_model(data, **candidate.to_fit_kwargs())
```

`mode="rules"` computes statistical evidence and the supplied calibrated rule
scores without network access. `mode="online"` obtains independent LLM scores,
validates all five families, applies the GP/IGP contradiction penalty once, and
fuses adjusted LLM scores with rule scores. `mode="replay"` uses saved raw LLM
responses without contacting a provider.

```python
from degradkit import DeepSeekClient, RecommendationConfig

client = DeepSeekClient.from_env()
recommendation = recommend_models(
    data,
    context={
        "object_name": "Lithium-ion battery",
        "degradation_measure": "capacity loss",
        "operating_environment": "Repeated charge-discharge cycling",
        "hypotheses": ["The dominant physical mechanism is unconfirmed."],
    },
    mode="online",
    client=client,
    config=RecommendationConfig(rule_weight=0.70),
)
recommendation.save("recommendation.json")
```

Set `DEEPSEEK_API_KEY` in your shell or IDE. Optional `DEEPSEEK_BASE_URL` and
`DEEPSEEK_MODEL` override the client defaults. The model identifier
`deepseek-v4-pro` is retained from the supplied backend and is configurable.
No environment file is automatically loaded, and keys are not stored in result
records. The client's key is also excluded from its object representation.

The default online workflow performs one literature tool request and one final
recommendation request. The tool retrieves up to four Crossref titles and
available abstracts. Returned evidence is labeled as `title_only` or `abstract`;
the package does not download full articles. `DeepSeekClient(research=False, ...)`
disables literature retrieval and uses one recommendation request. Dialogue
uses one request per turn. Temperatures remain 0.20 for recommendation and 0.35
for dialogue. The request shape follows the provider's
[tool-calling](https://api-docs.deepseek.com/guides/tool_calls/) and
[JSON-output](https://api-docs.deepseek.com/guides/json_mode/) interfaces.

The LLM receives compact diagnostics, confirmed engineering context, hypotheses,
and neutral process definitions. Raw trajectories, unit identifiers, rule
scores, calibrated coefficients, and fitted-model results are not included.
English prompts replace the original bilingual interface prompts. Unspecified
mechanistic priors remain unknown; free-form hypotheses do not become confirmed
rule evidence. Explicit structured priors can be supplied through
`RecommendationConfig(mechanism_priors={...})` using the source yes/no/unknown
fields documented in `MODULES.md`.

The frozen default coefficient profile is `seven-case-calibration-20261012`.
Its supplied numerical values are retained. Source evidence and raw rule-priority
thresholds remain available in `rule_recommendation`; exported priorities use
75/45/20 and the default candidate-inclusion threshold is 20. Final online scores
are `0.70 * rule_score + 0.30 * adjusted_llm_score`. GP and IGP receive a 30-point
LLM-score penalty when the negative-increment ratio is at least 0.20. Raw and
adjusted scores, penalty values, score components, coefficient version, and data
signature remain in the result record.

Model-family scores remain visible even if an implementation is inadmissible.
GP, IGP, and the current TEDP require strictly positive increments. Their
candidates are excluded when this requirement fails; observations are not
removed. WHDP candidates always have fixed effects. Random-effect candidates
require at least two units, and nonlinear WHDP profiling requires an eligible
unit with at least five positive-time observations. Fixed linear and nonlinear
benchmark configurations are retained for included, admissible families. Valid
rule and LLM time forms are combined. All eight source estimation scenarios
map to the existing `fit_model` arguments.

Provider or response-validation errors raise by default. An explicit
`fallback=True` in online mode returns an undiluted rule-only result with a
recorded reason and `llm_used=False`. It does not manufacture LLM scores or a
scripted dialogue.

For multi-turn context acquisition:

```python
from degradkit import RecommendationAgent

agent = RecommendationAgent(data, client=client)
turn = agent.reply("These observations measure lithium-ion battery capacity loss.")
print(turn["assistant_message"])
# Continue with agent.reply(...) when clarification is needed.
recommendation = agent.recommend()
```

The agent keeps confirmed facts, separate hypotheses, explicit corrections,
withdrawals, and local dialogue history. An unknown mechanism or threshold does
not block recommendation once object/component and indicator are known.

Replay a saved record with its original configuration:

```python
import json

with open("recommendation.json", encoding="utf-8") as stream:
    record = json.load(stream)
replayed = recommend_models(
    data, context=record["context"], mode="replay",
    llm_response=record["raw_llm_response"],
    config=RecommendationConfig(**record["metadata"]["configuration"]),
)
```

Replay expects raw scores, not the already adjusted `llm_recommendation` block.
Saved raw responses carry their data signature and reject a different dataset.
Run the offline example with `python examples/recommendation.py`. Add `--online`
and your own `--object`/`--indicator` context only when online calls are intended.

The included CSV is a small **synthetic** execution fixture, not an application
dataset or evidence for the manuscript. Run the same workflow with
`python examples/minimal.py examples/degradation.csv`.

## Input and output

Input uses one row per observation: `unit`, `time`, and `degradation`.
Column names can be supplied explicitly. `prepare_data` sorts each unit's
observations and recomputes adjacent increments. The initial degradation is
assumed to be known zero at time zero when that row is absent. An explicit
time-zero row must agree with the stated baseline.

For a decreasing performance indicator, provide its physical initial value:

```python
data = prepare_data(
    frame, unit="specimen", time="cycle", value="capacity",
    direction="decreasing", baseline=2.0,
)
```

`baseline` can also be a mapping from unit identifiers to initial values.
Use one consistent physical time unit and one degradation unit throughout.
The failure threshold is expressed in the resulting degradation units.
Data are never silently filtered to make a positive-increment model fit.

`fit_model` returns a `FitResult` with `parameters`, `estimates`, `history`,
`candidates`, `settings`, and `metadata`. Failed convergence is exposed and emits
a warning. `compare_models` rejects fits based on different prepared data.

## Model configurations

| Setting | Supported values |
| --- | --- |
| Process family | `WP`, `GP`, `IGP`, `TEDP`, `WHDP` |
| Time transformation | `linear`, `power`, `exp`, `auto` |
| Random-effect location | `none`, `eta`, `lambda`, `both` for WP/GP/IGP/TEDP |
| Random-effect family | `normal`, `lognormal`, `gamma`, `inverse_gaussian` |
| WHDP effects | Finite WP/GP/IGP mixture, without additional random effects |

`auto` screens the power and exponential transformations. It does not add a
linear candidate. Compare a separate linear fit when required. The positive
increment models GP, IGP, and TEDP require strictly positive observed increments.
WP and WHDP accept signed increments. WHDP activates WP for nonpositive
increments; set `allow_wp_when_all_positive=True` to permit it in positive data.

```python
mixed = fit_model(
    data, "GP", time_form="power", random_effect="eta",
    eta_dist="gamma",
    options={"quadrature_nodes_1d": 31, "em_max_iter": 250},
)
```

`options` accepts the numerical controls returned by
`degradkit.inference.options.default_options(model)`. Each fit owns its settings;
there is no process-wide mutable configuration. Useful controls include
`seed`, `n_restarts`, `maxiter`, `em_max_iter`, `em_tol`,
`quadrature_nodes_1d`, `quadrature_nodes_2d`, and time-scale bounds.

## Numerical conventions

- WP uses mean `eta * delta` and variance `delta / lambda`.
- GP uses shape `lambda * delta` and scale `eta / lambda`.
- IGP uses mean `eta * delta` and shape `lambda * delta**2`.
- General TEDP retains the supplied **positive-increment saddlepoint** log
  density. It is not an exact compound-Poisson implementation for `1 < rho < 2`;
  zero increments and the atom at zero are not modeled. TEDP CDF diagnostics
  normalize and integrate that positive density numerically.
- Fixed-effect TEDP profiles `rho` and optionally refines the fixed-effect
  parameters jointly. In each random-effect configuration, that estimate is
  only an initial value: `rho` is re-estimated during every iteration.
  Rate effects update `(rho, lambda, d)`, precision effects update
  `(rho, eta, d)`, and joint effects update `(rho, d)` after the population
  moment update. Linear fits keep `d=1`. `rho` is counted once as an estimated
  parameter; nonlinear rate/precision fits have 5 parameters and joint fits 6.
  The retained `fix_rho_in_random_effect_models` option must be `False`.
  See [MANUSCRIPT_ALIGNMENT.md](MANUSCRIPT_ALIGNMENT.md) for the section mapping
  and [CHANGELOG.md](CHANGELOG.md) for the version 0.2.1 change.
- Random effects are integrated at the unit level using quantile nodes and
  log-sum-exp. The supplied posterior-moment update iterations are retained.
  They are EM-style approximations, without a guarantee of an exact M-step or
  monotone likelihood increase for every distribution. Inspect histories.
- Quantile quadrature uses the fitted probability window, by default
  `[0.005, 0.995]`, with equal normalized weights, as in the source scripts.
  Increase node counts and check the probability window for sensitive results.
- A normal effect is truncated to positive values when the parameter's support
  requires it. Its supplied `mean` and `cv` describe the underlying normal
  location and scale, not the exact moments after truncation. WP normal drift
  effects remain untruncated.
- WHDP estimates component parameters and regularized weights by MAP-EM. Its
  nonlinear time parameter is profiled on cumulative trajectories before the
  mixture fit. Information criteria use the unpenalized increment log likelihood
  at the resulting estimates; the time parameter is counted when profiled.
- IC sample size is the number of fitted increments. Approximate-density and
  penalized-fit rankings retain their approximation status.

## Diagnostics and reliability

`diagnose_fit` returns PIT values, P-P and normal-score Q-Q discrepancies, and
KS reference statistics without drawing figures. Random-effect PIT values use
the population marginal increment distribution. The reported KS reference
p-value is descriptive; it is not calibrated for parameter estimation or
dependence between increments from the same unit.

`assess_reliability` requires an increasing grid starting at zero. Conditional
WP first-passage probabilities and GP/IGP threshold probabilities are analytic.
Population curves average over the fitted random effects. The default TEDP
and positive-drift WHDP reference curves use the source normal moment
approximation. These approximations are labeled in the result.

WHDP also supports the supplied stepwise path algorithm:

```python
hybrid = fit_model(data, "WHDP", time_form="linear")
life = assess_reliability(
    hybrid, np.linspace(0, 50, 501), threshold=15,
    method="monte_carlo", n_paths=10000,
    step_size=0.05, seed=20260530,
)
```

This algorithm redraws a WP/GP/IGP component at **each operational-time step**.
Step size therefore defines the simulated approximation; it is not a
step-size-independent continuous-time process specification. Crossing
interpolation is inherited and can be disabled with
`interpolate_crossing=False`. The finite-step algorithm does not account for
unobserved Brownian bridge crossings between grid points. Inspect sensitivity
to both time step and path count.

Uncrossed paths remain in the Monte Carlo denominator. Quantiles outside the
evaluation horizon are `NaN`. `restricted_mean` is the integral of survival
over the supplied finite grid; it is **not** a full mean lifetime. No tail
completion or normalization of the observed failures is performed.

## Optional simulation utility

`tools/generate_data.py` retains the simulation algorithms outside `src`.
It is not installed as part of `degradkit` and is not a toolbox module in the
manuscript. It returns English observation and unit-parameter tables without
plotting or automatic folder creation. Import `default_config` and `generate`
from that file when preparing separate simulation experiments.

## Contents and validation

See [MODULES.md](MODULES.md) for the complete module and interface map and
[PROVENANCE.md](PROVENANCE.md) for retained algorithms and normalization changes.

```bash
python -m unittest discover -s tests -v
```

The 58 automated tests include the existing numerical tests and recommendation
evidence, fusion, candidate dispatch, response replay, context corrections,
provider failures, and mocked HTTP/literature tool calls. The online tests use
[HTTPX mock transports](https://www.python-httpx.org/advanced/transports/) and do
not call a paid provider. No live-provider result is claimed by this validation.
Install the `llm` extra to include the HTTP transport tests.

Version 0.2.1 adds seven TEDP regression tests for joint rho updates, parameter
counts, final likelihood and propagation to diagnostics and reliability.
The `validation/` directory records the local test run and comparisons against
the supplied standalone TEDP estimator, including a mixed-distribution joint
effect. The local run uses short synthetic fits to check implementation and
does not reproduce manuscript application tables.

Uploading this folder does not publish a PyPI package or deploy the web app.
