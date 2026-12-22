[DegradKit](../README.md) / Model recommendation

# Model recommendation

Use recommendations to choose configurations to fit. A recommendation score
measures how closely a family matches the screening rules or supplied context.
Use [model fitting and diagnostics](modeling.md) to evaluate the candidates
against observations.

| Mode | Input | Network access |
| --- | --- | --- |
| `rules` | Prepared observations and optional context | Offline |
| `online` | Observations, engineering context, and an API client | External provider and optional literature search |
| `replay` | Original data and a saved raw LLM response | Offline |

## Offline screening

Run `python examples/recommendation.py` from the repository root. For the
same workflow in Python, prepare the sample observations once.

```python
import pandas as pd
from degradkit import prepare_data

data = prepare_data(pd.read_csv("examples/degradation.csv"))
```

The following example fits one fixed-effect candidate with linear time.

```python
from degradkit import recommend_models, fit_model

recommendation = recommend_models(data, mode="rules")
print(recommendation.ranking[
    ["model", "score", "priority", "admissible", "included"]
])

for candidate in recommendation.candidates:
    if candidate.time_form == "linear" and candidate.random_effect == "none":
        fit = fit_model(data, **candidate.to_fit_kwargs())
        print(fit.summary())
        break
```

`mode="rules"` computes statistical evidence and the supplied calibrated rule
scores without network access. `mode="online"` obtains independent LLM scores,
validates all five families, applies the GP/IGP contradiction penalty once, and
fuses adjusted LLM scores with rule scores. `mode="replay"` uses saved raw LLM
responses without contacting a provider.

## Online recommendation

Install the optional client with `python -m pip install ".[llm]"` and set
`DEEPSEEK_API_KEY` outside your source code. Running this example sends a
request to an external service and may incur charges. Use context that you
are permitted to share. The battery description below is illustrative.

```python
from degradkit import DeepSeekClient, RecommendationConfig, recommend_models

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

Optional `DEEPSEEK_BASE_URL` and
`DEEPSEEK_MODEL` override the client defaults. The model identifier
`deepseek-v4-pro` is retained from the supplied backend and is configurable.
No environment file is automatically loaded, and keys are not stored in result
records. The client's key is also excluded from its object representation.

The default online workflow performs one literature tool request and one final
recommendation request. The tool retrieves up to four Crossref titles and
available abstracts. Returned evidence is labeled as `title_only` or `abstract`.
The search excludes full articles. `DeepSeekClient.from_env(research=False)`
disables literature retrieval and uses one recommendation request. Dialogue
uses one request per turn. Temperatures remain 0.20 for recommendation and 0.35
for dialogue. The request shape follows the provider's
[tool-calling](https://api-docs.deepseek.com/guides/tool_calls/) and
[JSON-output](https://api-docs.deepseek.com/guides/json_mode/) interfaces.

## Data sent to the provider

The LLM receives compact diagnostics, confirmed engineering context, hypotheses,
and neutral process definitions. Raw trajectories, unit identifiers, rule
scores, calibrated coefficients, and fitted-model results are not included.
The client uses English prompts. Unspecified mechanistic priors remain unknown.
Free-form hypotheses do not become confirmed
rule evidence. Explicit structured priors can be supplied through
`RecommendationConfig(mechanism_priors={...})` using the source yes/no/unknown
fields documented in the [module map](../MODULES.md).

## Scores and eligibility

The frozen default coefficient profile is `seven-case-calibration-20261012`.
Its supplied numerical values are retained. Source evidence and raw rule-priority
thresholds remain available in `rule_recommendation`. Exported priorities use
75/45/20 and the default candidate-inclusion threshold is 20. Final online scores
are `0.70 * rule_score + 0.30 * adjusted_llm_score`. GP and IGP receive a 30-point
LLM-score penalty when the negative-increment ratio is at least 0.20. Raw and
adjusted scores, penalty values, score components, coefficient version, and data
signature remain in the result record.

Model-family scores remain visible even if an implementation is inadmissible.
GP, IGP, and the current TEDP require strictly positive increments. Their
candidates are excluded when this requirement fails. All observations are
retained. WHDP candidates always have fixed effects. Random-effect candidates
require at least two units, and nonlinear WHDP profiling requires an eligible
unit with at least five positive-time observations. Fixed linear and nonlinear
benchmark configurations are retained for included, admissible families. Valid
rule and LLM time forms are combined. All eight source estimation scenarios
map to the existing `fit_model` arguments.

Provider or response-validation errors raise by default. An explicit
`fallback=True` in online mode returns an undiluted rule-only result with a
recorded reason and `llm_used=False`. It does not manufacture LLM scores or a
scripted dialogue.

## Multi-turn dialogue

To collect engineering context over several turns, reuse the online client.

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

## Replay a saved recommendation

Use the same prepared observations and the JSON file saved in the
[online example](#online-recommendation). This step needs no API key.

```python
import json
from degradkit import RecommendationConfig, recommend_models

with open("recommendation.json", encoding="utf-8") as stream:
    record = json.load(stream)
replayed = recommend_models(
    data, context=record["context"], mode="replay",
    llm_response=record["raw_llm_response"],
    config=RecommendationConfig(**record["metadata"]["configuration"]),
)
```

Replay expects raw scores from `raw_llm_response` before adjustment.
Saved raw responses carry their data signature and reject a different dataset.
