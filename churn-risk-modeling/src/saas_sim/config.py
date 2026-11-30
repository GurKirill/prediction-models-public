"""Resolve standalone run YAML and freeze illustrative world parameters."""

from collections.abc import Mapping
from dataclasses import fields, replace
from math import isfinite
from pathlib import Path

import pandas as pd
import yaml

from temporal_ml.config import Config

CONFIGS = Path(__file__).parent / "defaults"


def _read(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def resolve(config):
    world = _read(f"world_{config.world.lower()}")["simulation"]
    unknown = set(config.simulation) - set(world)
    if unknown:
        raise ValueError(f"Unknown simulator parameters {sorted(unknown)}")
    params = {**world, **config.simulation}
    from .engine import STATIC, DAILY

    if tuple(params["static_streams"]) != STATIC or tuple(params["daily_streams"]) != DAILY:
        raise ValueError("Draw layout differs from versioned kernel")
    for name in ("initial_area_weights", "new_area_weights", "adoption_capacity_weights"):
        weights = params[name]
        if (
            len(weights) != 7
            or any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in weights)
            or not isfinite(sum(weights))
            or sum(weights) <= 0
        ):
            raise ValueError(f"Invalid seven-area distribution {name}")
    if params["initial_area_weights"][-1] != 0:
        raise ValueError("Integration adoption starts after launch")
    probabilities = (
        "new_area_daily",
        "delta_split_probability",
        "third_member_probability",
        "two_day_lag_quantile",
        "one_day_lag_quantile",
        "champion_departure_observed",
        "duplicate_probability",
        "clock_skew_probability",
        "mobile_fraction",
        "mobile_optout",
        "internal_fraction",
        "size_missing_partner",
        "size_missing_other",
        "long_lag_probability",
        "engagement_persistence",
        "shock_probability",
        "shock_persistence",
        "champion_loss",
        "champion_return",
        "employee_join",
        "employee_leave",
        "role_change",
        "closure_daily",
        "abrupt_probability",
        "winddown_finish",
        "reversal_daily",
        "payment_failure",
        "recovery_daily",
        "reactivation_daily",
        "plan_change",
    )
    if any(not 0 <= params[k] <= 1 for k in probabilities):
        raise ValueError("Each configured probability must lie in [0,1]")
    if (
        not params["long_lag_probability"]
        <= params["two_day_lag_quantile"]
        <= params["one_day_lag_quantile"]
    ):
        raise ValueError("Lag quantiles must be cumulative and ordered")
    if any(not 0 <= params[k] < 1 for k in ("season_amplitude", "signup_season_amplitude")):
        raise ValueError("Season amplitudes must preserve positive daily signup and activity rates")
    if not 0 <= params["long_lag_min"] <= params["long_lag_max_days"]:
        raise ValueError("Long-lag limits must be ordered")
    positive = ("incident_interval", "incident_duration", "long_lag_max_days")
    if any(type(params[k]) is not int or params[k] <= 0 for k in positive):
        raise ValueError("Incident period, duration and maximum lag must be positive integers")
    if params["version"] != 2 or params["incident_duration"] >= params["incident_interval"]:
        raise ValueError("Unsupported simulator version or overlapping incident schedule")
    return replace(config, simulation=params)


def config_dict(config):
    def plain(value):
        if isinstance(value, Mapping):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return list(map(plain, value))
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        return value

    return {f.name: plain(getattr(config, f.name)) for f in fields(config)}


def load_config(path, *, world=None):
    config = Config.from_yaml(path)
    if world is not None:
        config = replace(config, world=world)
    return resolve(config)
