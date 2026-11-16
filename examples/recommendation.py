"""Run recommendation and fit one exported candidate; online access is explicit."""

import argparse
from pathlib import Path

import pandas as pd

from degradkit import DeepSeekClient, fit_model, prepare_data, recommend_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=str(Path(__file__).with_name("degradation.csv")))
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--object", default="")
    parser.add_argument("--indicator", default="cumulative degradation")
    parser.add_argument("--save", help="Write the recommendation record to this JSON file.")
    args = parser.parse_args()
    data = prepare_data(pd.read_csv(args.data))
    context = {"object_name": args.object, "degradation_measure": args.indicator}
    result = recommend_models(
        data, context, mode="online" if args.online else "rules",
        client=DeepSeekClient.from_env() if args.online else None,
    )
    print(result.ranking[["model", "score", "priority", "admissible", "included"]].to_string(index=False))
    if args.save:
        result.save(args.save)
    candidates = [item for item in result.candidates if item.time_form == "linear" and item.random_effect == "none"]
    if candidates:
        fitted = fit_model(data, **candidates[0].to_fit_kwargs())
        print(fitted.summary().to_string(index=False))


if __name__ == "__main__":
    main()
