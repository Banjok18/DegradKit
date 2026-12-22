<p align="center">
  <img src="docs/assets/degradkit.png" width="82" height="82" alt="DegradKit logo">
</p>

<h1 align="center">DegradKit</h1>

<p align="center"><strong>Stochastic degradation modeling and reliability assessment in Python</strong></p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-2563ab" alt="Python 3.10 or later"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Noncommercial%20research-0b776b" alt="Noncommercial research license"></a>
  <a href="https://degradkit1.top/"><img src="https://img.shields.io/badge/Web%20app-Closed%20source-243b5a" alt="Closed-source web application"></a>
</p>

<p align="center">
  <a href="https://degradkit1.top/"><strong>Open the web app</strong></a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#citation">Citation</a>
</p>

**When will a component cross its failure threshold?** DegradKit uses repeated
measurements to fit and compare stochastic degradation models. The fitted
models estimate how long components will last and how likely they are to
survive to a given time.

Run the full numerical analysis locally with `degradkit-core` without an API
key, or use the separate [closed-source web app](https://degradkit1.top/).

<picture>
  <source media="(max-width: 620px)" srcset="docs/assets/reliability-mobile.svg">
  <img src="docs/assets/reliability.svg" alt="Four synthetic degradation trajectories through time 9 and the fitted Wiener survival curve. At threshold 15 the estimated median lifetime is 16.64 time units.">
</picture>

*In the [synthetic example](#quick-start), observations end at time 9.
The model projects a median lifetime of 16.64 time units for a threshold of 15.*

## Key features

- **Model recommendation.** Screen candidates using statistical rules, optionally add engineering context with an LLM, or replay a saved response offline.
- **Parameter estimation.** Fit five process families with linear, power, or exponential time transformations. Model variation between units with random effects.
- **Model comparison.** Rank fits by AIC, AICc, or BIC. Inspect convergence, P–P and Q–Q discrepancies, and probability integral transform values.
- **Reliability assessment.** Estimate survival probabilities, lifetime densities, quantiles, and the restricted mean lifetime over a chosen horizon.

## Installation

Use Python 3.10 or later. Install the package from source and verify the
installed version. The core dependencies are NumPy, SciPy, and pandas.

```bash
git clone https://github.com/Banjok18/DegradKit.git
cd DegradKit
python -m pip install .
python -c "import degradkit as dk; print(dk.__version__)"
```

For editable development, use `python -m pip install -e .`. For optional online
recommendations, use `python -m pip install ".[llm]"` and follow the
[recommendation guide](docs/recommendation.md#online-recommendation).

## Quick start

Run this example from the repository root. The [sample CSV](examples/degradation.csv)
has one row per observation, with columns `unit`, `time`, and `degradation`.
Failure occurs when cumulative degradation first reaches **15**.

```python
import numpy as np
import pandas as pd
import degradkit as dk

data = dk.prepare_data(pd.read_csv("examples/degradation.csv"))
wp = dk.fit_model(data, "WP", time_form="power")
gp = dk.fit_model(data, "GP", time_form="power")

ranking = dk.compare_models([wp, gp], criterion="AICc")
print(ranking[["model", "AICc", "converged"]].round(2))

# Both fits converge on the sample data. The Wiener model has the lower AICc.
times = np.linspace(0, 100, 401)
life = dk.assess_reliability(wp, times, threshold=15)
print(life.quantiles.round(2))
```

On these data, the Wiener process scores **23.69** on AICc and the gamma
process scores **27.60**. The fitted Wiener model gives the following estimates.

| Fraction expected to have failed | Time from the baseline |
| --- | ---: |
| 10% | 14.45 |
| 50% | 16.64 |
| 90% | 19.16 |

For the full survival curve, inspect `life.curves[["time", "survival"]]`.
Before interpreting the estimate, check `dk.diagnose_fit(data, wp).metrics`
and the [model assumptions](docs/modeling.md#numerical-conventions).

## Supported models

| ID | Process | Permitted increments | Random effects |
| --- | --- | --- | --- |
| `WP` | Wiener | Positive, zero, or negative | Rate, precision, or both |
| `GP` | Gamma | Strictly positive | Rate, precision, or both |
| `IGP` | Inverse Gaussian | Strictly positive | Rate, precision, or both |
| `TEDP` | Tweedie exponential dispersion | Strictly positive in this implementation | Rate, precision, or both |
| `WHDP` | Weighted Hybrid Degradation Process | Positive, zero, or negative | Fixed effects only |

If your instrument measures a decreasing quantity such as battery capacity,
[convert readings to degradation](docs/modeling.md#input-and-output) using
the initial value. Express the threshold in the same units as the resulting loss.

## Examples

These scripts run offline on the bundled synthetic data. For example, run
`python examples/minimal.py` to examine the gamma model on the same observations.

| Script | What to look for |
| --- | --- |
| [Fit and compare two models](examples/minimal.py) | Compare WP and GP, then inspect diagnostics and lifetime quantiles for GP. |
| [Recommend candidates](examples/recommendation.py) | Compare rule scores, check admissibility, and fit a recommended configuration. |
| [Estimate TEDP random effects](examples/tedp_random_effects.py) | Track the variance power `rho` and convergence across four configurations. |

## Documentation

- [Modeling guide](docs/modeling.md) · Input format, random effects, numerical approximations, diagnostics, and reliability methods.
- [Recommendation guide](docs/recommendation.md) · Offline rules, optional DeepSeek access, data sharing, and replay.
- [API and module map](MODULES.md) · Functions, return types, and configuration options.
- [Manuscript mapping](MANUSCRIPT_ALIGNMENT.md) · Notation and package interfaces for Sections 3.1–3.5.
- [Validation records](validation/README.md) · Regression tests and synthetic comparisons with the reference implementation.
- [Algorithm provenance](PROVENANCE.md) · Implementation history and numerical conventions.
- [Changelog](CHANGELOG.md) · Changes by version.

## Citation

> Banjok18. *DegradKit* (version 0.2.2.dev0) [Computer software].
> [GitHub repository](https://github.com/Banjok18/DegradKit).

Use the version you ran (`dk.__version__`) and include the Git commit
(`git rev-parse HEAD`). Record the model, time transformation, random effects,
failure threshold, and evaluation horizon so others can reproduce your analysis.

## License

The [DegradKit Core Noncommercial Research License 1.0](LICENSE) permits use,
modification, and sharing for noncommercial scientific research and paper
reproduction. Keep the license and copyright notice with copies, identify
changes, and share under the same terms. You may publish your own findings and
figures, including in commercial journals.

**Commercial use requires a separate written license.** The web application,
its implementation, and the DegradKit logo and icons are outside the core
license. The [earlier MIT distribution of 0.2.1](https://github.com/Banjok18/DegradKit/blob/20d9bc0d5d76211a919d2233bc487c000222d645/LICENSE)
retains its original permissions.

## Support

[Open an issue](https://github.com/Banjok18/DegradKit/issues) for questions,
bug reports, or licensing inquiries. For a reproducible bug report, include
your Python and DegradKit versions and a small synthetic example. Keep private
data and API keys out of public issues.
