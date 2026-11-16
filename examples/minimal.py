"""Run the numerical workflow on a supplied long-format observation CSV."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from degradkit import (
    prepare_data,
    fit_model,
    compare_models,
    diagnose_fit,
    assess_reliability,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv", nargs="?", type=Path, default=Path(__file__).with_name("degradation.csv")
    )
    parser.add_argument("--threshold", type=float, default=15.0)
    parser.add_argument("--horizon", type=float, default=100.0)
    args = parser.parse_args()
    data = prepare_data(pd.read_csv(args.csv))
    wiener = fit_model(data, "WP", time_form="power")
    gamma = fit_model(data, "GP", time_form="power")
    print(compare_models([wiener, gamma]))
    print(diagnose_fit(data, gamma).metrics)
    life = assess_reliability(gamma, np.linspace(0, args.horizon, 401), args.threshold)
    print(life.quantiles)
    print("Restricted mean over the evaluation horizon:", life.restricted_mean)


if __name__ == "__main__":
    main()
