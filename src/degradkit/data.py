"""Prepare cumulative degradation observations and adjacent increments."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DegradationData:
    observations: pd.DataFrame
    increments: pd.DataFrame
    signature: str

    @property
    def n_units(self) -> int:
        return int(self.observations["unit"].nunique())

    @property
    def n_increments(self) -> int:
        return len(self.increments)

    def check_integrity(self) -> None:
        if _signature(self.observations, self.increments) != self.signature:
            raise ValueError(
                "Prepared data have been modified. Call prepare_data again."
            )


def _signature(observations, increments):
    digest = sha256()
    for frame in (observations, increments):
        digest.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    return digest.hexdigest()


def prepare_data(
    frame: pd.DataFrame,
    *,
    unit: str = "unit",
    time: str = "time",
    value: str = "degradation",
    direction: str = "increasing",
    baseline: float | Mapping = 0.0,
) -> DegradationData:
    """Convert observations to degradation relative to a known time-zero baseline.

    A decreasing performance indicator requires its initial value as baseline.
    A missing time-zero row implies known degradation zero at time zero.
    """
    if direction not in {"increasing", "decreasing"}:
        raise ValueError("direction must be increasing or decreasing.")
    if len({unit, time, value}) != 3:
        raise ValueError("unit, time and value must name different columns.")
    missing = {unit, time, value} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    obs = frame[[unit, time, value]].copy()
    obs.columns = ["unit", "time", "degradation"]
    if obs.empty or obs["unit"].isna().any():
        raise ValueError("Provide observations with nonmissing unit identifiers.")
    for column in ("time", "degradation"):
        obs[column] = pd.to_numeric(obs[column], errors="raise").astype(float)
        if not np.isfinite(obs[column]).all():
            raise ValueError(f"{column} must contain finite numeric values.")
    if (obs["time"] < 0).any():
        raise ValueError("Observation times must be nonnegative.")
    if obs.duplicated(["unit", "time"]).any():
        raise ValueError("Repeated observation times within a unit are not allowed.")
    if isinstance(baseline, Mapping):
        offsets = obs["unit"].map(baseline)
        if offsets.isna().any():
            raise ValueError("baseline must contain a value for every unit.")
    else:
        offsets = float(baseline)
    values = np.asarray(obs["degradation"] - offsets, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("The baseline must be finite.")
    obs["degradation"] = values if direction == "increasing" else -values
    zero_rows = obs["time"] == 0
    if not np.allclose(obs.loc[zero_rows, "degradation"], 0, atol=1e-10, rtol=0):
        raise ValueError("Time-zero degradation must be zero relative to baseline.")
    codes, _ = pd.factorize(obs["unit"], sort=False)
    obs["_order"] = codes
    obs = (
        obs.sort_values(["_order", "time"], kind="stable")
        .drop(columns="_order")
        .reset_index(drop=True)
    )
    grouped = obs.groupby("unit", sort=False)
    intervals = obs.copy()
    intervals["previous_time"] = grouped["time"].shift(1).fillna(0.0)
    previous_value = grouped["degradation"].shift(1).fillna(0.0)
    intervals["increment"] = intervals["degradation"] - previous_value
    intervals["dt"] = intervals["time"] - intervals["previous_time"]
    intervals = intervals.loc[intervals["dt"] > 0].reset_index(drop=True)
    if intervals.empty:
        raise ValueError("At least one positive observation interval is required.")
    return DegradationData(obs, intervals, _signature(obs, intervals))


def unit_groups(frame: pd.DataFrame) -> list[dict]:
    return [
        {
            "t": group["time"].to_numpy(),
            "previous_time": group["previous_time"].to_numpy(),
            "dy": group["increment"].to_numpy(),
        }
        for _, group in frame.groupby("unit", sort=False)
    ]
