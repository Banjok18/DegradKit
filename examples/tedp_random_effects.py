"""Compare independently estimated TEDP variance indices on observation data."""
from pathlib import Path
import argparse
import pandas as pd

from degradkit import prepare_data, fit_model, compare_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path,
                        default=Path(__file__).with_name("degradation.csv"))
    parser.add_argument("--time-form", choices=("linear", "power", "exp"), default="power")
    parser.add_argument("--iterations", type=int, default=250)
    args = parser.parse_args()
    data = prepare_data(pd.read_csv(args.csv))
    fits = []
    for effect in ("none", "eta", "lambda", "both"):
        result = fit_model(
            data, "TEDP", time_form=args.time_form, random_effect=effect,
            eta_dist="gamma", lambda_dist="gamma",
            options={"em_max_iter": args.iterations},
        )
        fits.append(result)
        print("\nRandom effect:", effect)
        print(result.parameters)
        print("Converged:", result.converged)
        if not result.history.empty:
            print(result.history[["iter", "rho", "d", "loglik"]].tail())
    print("\nInformation criteria:")
    print(compare_models(fits))


if __name__ == "__main__":
    main()

