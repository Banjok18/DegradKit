[DegradKit](../README.md) / Modeling guide

# Modeling degradation and estimating lifetime

Run the examples from the repository root after [installation](../README.md#installation).
The following setup loads four synthetic trajectories. The bundled data illustrate
the software and do not represent the application cases in the manuscript.

```python
import numpy as np
import pandas as pd
from degradkit import prepare_data, fit_model, assess_reliability

frame = pd.read_csv("examples/degradation.csv")
data = prepare_data(frame)
```

## Input and output

Each row records one observation with `unit`, `time`, and `degradation` columns.
Column names can be supplied explicitly. `prepare_data` sorts each unit's
observations and recomputes adjacent increments. The initial degradation is
assumed to be known zero at time zero when that row is absent. An explicit
time-zero row must agree with the stated baseline.

For a decreasing performance indicator, provide its physical initial value.
Here a cell starts at 2.0 Ah. A measured capacity of 1.8 Ah corresponds to
0.2 Ah of degradation.

```python
capacity = pd.DataFrame({
    "specimen": ["A", "A", "A"],
    "cycle": [0, 100, 200],
    "capacity": [2.0, 1.9, 1.8],
})
loss = prepare_data(
    capacity, unit="specimen", time="cycle", value="capacity",
    direction="decreasing", baseline=2.0,
)
```

`baseline` can also be a mapping from unit identifiers to initial values.
Use one consistent physical time unit and one degradation unit throughout.
Specify the failure threshold in units of degradation, such as Ah lost.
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
increments. To allow WP on strictly positive data, pass
`options={"allow_wp_when_all_positive": True}` to `fit_model` for WHDP.

```python
mixed = fit_model(
    data, "GP", time_form="power", random_effect="eta",
    eta_dist="gamma",
    options={"quadrature_nodes_1d": 31, "em_max_iter": 250},
)
```

`options` accepts the numerical controls returned by
`degradkit.inference.options.default_options(model)`. Each fit owns its settings.
Useful controls include
`seed`, `n_restarts`, `maxiter`, `em_max_iter`, `em_tol`,
`quadrature_nodes_1d`, `quadrature_nodes_2d`, and time-scale bounds.

## Numerical conventions

Here `delta` is the increment in transformed time.

- WP uses mean `eta * delta` and variance `delta / lambda`.
- GP uses shape `lambda * delta` and scale `eta / lambda`.
- IGP uses mean `eta * delta` and shape `lambda * delta**2`.
- General TEDP retains the supplied **positive-increment saddlepoint** log
  density. For `1 < rho < 2` this approximation omits the probability mass
  at zero found in the compound-Poisson model. TEDP CDF diagnostics
  normalize and integrate that positive density numerically.
- Fixed-effect TEDP profiles `rho` and optionally refines the fixed-effect
  parameters jointly. In each random-effect configuration, that estimate is
  only an initial value. The algorithm re-estimates `rho` during every iteration.
  Rate effects update `(rho, lambda, d)`, precision effects update
  `(rho, eta, d)`, and joint effects update `(rho, d)` after the population
  moment update. Linear fits keep `d=1`. `rho` is counted once as an estimated
  parameter. Nonlinear rate/precision fits have 5 parameters and joint fits 6.
  The retained `fix_rho_in_random_effect_models` option must be `False`.
  See [MANUSCRIPT_ALIGNMENT.md](../MANUSCRIPT_ALIGNMENT.md) for the section mapping
  and [CHANGELOG.md](../CHANGELOG.md) for the version 0.2.1 change.
- Random effects are integrated at the unit level using quantile nodes and
  log-sum-exp. The supplied posterior-moment update iterations are retained.
  They are EM-style approximations, without a guarantee of an exact M-step or
  monotone likelihood increase for every distribution. Inspect histories.
- Quantile quadrature uses the fitted probability window, by default
  `[0.005, 0.995]`, with equal normalized weights, as in the source scripts.
  Increase node counts and check the probability window for sensitive results.
- A normal effect is truncated to positive values when the parameter's support
  requires it. Its supplied `mean` and `cv` describe the underlying normal
  location and scale. Truncation changes the moments. WP normal drift
  effects remain untruncated.
- WHDP estimates component parameters and regularized weights by MAP-EM. Its
  nonlinear time parameter is profiled on cumulative trajectories before the
  mixture fit. Information criteria use the unpenalized increment log likelihood
  at the resulting estimates. The time parameter is counted when profiled.
- Information-criterion sample size is the number of fitted increments. Approximate-density and
  penalized-fit rankings retain their approximation status.

## Diagnostics and reliability

`diagnose_fit` returns PIT values, P-P and normal-score Q-Q discrepancies, and
KS reference statistics without drawing figures. Random-effect PIT values use
the population marginal increment distribution. The reported KS reference
p-value is descriptive. It is not calibrated for parameter estimation or
dependence between increments from the same unit.

`assess_reliability` requires an increasing grid starting at zero. Conditional
WP first-passage probabilities and GP/IGP threshold probabilities are analytic.
Population curves average over the fitted random effects. The default TEDP
and positive-drift WHDP reference curves use the source normal moment
approximation. These approximations are labeled in the result.

For WHDP, you can also simulate paths on a discrete time grid.

```python
hybrid = fit_model(data, "WHDP", time_form="linear")
life = assess_reliability(
    hybrid, np.linspace(0, 50, 501), threshold=15,
    method="monte_carlo", n_paths=10000,
    step_size=0.05, seed=20260530,
)
```

This algorithm redraws a WP/GP/IGP component at **each operational-time step**.
Step size therefore defines the simulated approximation. It is not a
step-size-independent continuous-time process specification. Crossing
interpolation is inherited and can be disabled with
`interpolate_crossing=False`. The finite-step algorithm does not account for
unobserved Brownian bridge crossings between grid points. Inspect sensitivity
to both time step and path count.

Uncrossed paths remain in the Monte Carlo denominator. Quantiles outside the
evaluation horizon are `NaN`. `restricted_mean` is the integral of survival
over the supplied finite grid. Its value depends on the chosen horizon. No tail
completion or normalization of the observed failures is performed.

## Optional simulation utility

[tools/generate_data.py](../tools/generate_data.py) retains the simulation algorithms outside `src`.
It is not installed as part of `degradkit` and is not a toolbox module in the
manuscript. It returns English observation and unit-parameter tables without
plotting or automatic folder creation. Import `default_config` and `generate`
from that file when preparing separate simulation experiments.

## Testing and validation

See [MODULES.md](../MODULES.md) for the complete module and interface map and
[PROVENANCE.md](../PROVENANCE.md) for retained algorithms and normalization changes.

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
The [validation directory](../validation/README.md) records the local test run and comparisons against
the supplied standalone TEDP estimator, including a mixed-distribution joint
effect. The local run uses short synthetic fits to check implementation and
does not reproduce manuscript application tables.
