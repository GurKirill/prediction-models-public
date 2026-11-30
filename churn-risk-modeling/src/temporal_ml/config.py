"""Immutable, explicitly supplied temporal and run settings."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import yaml

_MODE_DEFAULTS = {
    "quick": (30, 1500, 2, 1),
    "medium": (36, 5000, 3, 2),
    "full": (48, 12000, 4, 2),
}


def as_utc(value, *, midnight=False):
    """Convert a scalar to UTC and enforce UTC day boundaries when requested."""
    result = pd.to_datetime(value, utc=True)
    if not isinstance(result, pd.Timestamp) or pd.isna(result):
        raise ValueError(f"Expected one valid timestamp, received {value!r}")
    if midnight and result != result.normalize():
        raise ValueError(f"Expected a UTC midnight boundary, received {value!r}")
    return result


def utc_series(values, *, midnight=False, nullable=False):
    """Normalize a timestamp column without rounding away clock time."""
    result = pd.to_datetime(values, utc=True, format="mixed")
    if not nullable and result.isna().any():
        raise ValueError(f"Missing timestamp in {values.name}")
    if midnight and (result.notna() & result.ne(result.dt.normalize())).any():
        raise ValueError(f"Expected UTC midnight timestamps in {values.name}")
    return result


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class Config:
    mode: str = "quick"
    seed: int = 2021
    world: str = "A"
    history_start: pd.Timestamp = pd.Timestamp("2021-01-01", tz="UTC")
    history_months: int | None = None
    organizations: int | None = None
    outer_folds: int | None = None
    inner_folds: int | None = None
    label_lag_days: int = 3
    activation_days: int = 14
    activation_outcome_start_day: int = 28
    activation_outcome_weeks: int = 4
    activation_min_weeks: int = 3
    churn_horizon_days: int = 45
    churn_grace_days: int = 14
    retry_days: int = 7
    calendars: Mapping = field(default_factory=dict)
    simulation: Mapping = field(default_factory=dict)
    modeling: Mapping = field(default_factory=dict)
    diagnostics: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in _MODE_DEFAULTS or self.world not in {"A", "B"}:
            raise ValueError("Expected a known mode and world A or B")
        names = ("history_months", "organizations", "outer_folds", "inner_folds")
        for name, default in zip(names, _MODE_DEFAULTS[self.mode], strict=True):
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)
        start = as_utc(self.history_start, midnight=True)
        if start.day != 1:
            raise ValueError("history_start must be the first day of a calendar month")
        object.__setattr__(self, "history_start", start)
        for name in (
            *names,
            "seed",
            "label_lag_days",
            "activation_days",
            "activation_outcome_start_day",
            "activation_outcome_weeks",
            "activation_min_weeks",
            "churn_horizon_days",
            "churn_grace_days",
            "retry_days",
        ):
            value = getattr(self, name)
            minimum = 0 if name in {"seed", "label_lag_days", "churn_grace_days"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.activation_days > self.activation_outcome_start_day:
            raise ValueError("Activation prediction must precede the outcome")
        if self.activation_min_weeks > self.activation_outcome_weeks:
            raise ValueError("The required active weeks cannot exceed the outcome length")
        for name in ("calendars", "simulation", "modeling", "diagnostics"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must be a mapping")
            object.__setattr__(self, name, _freeze(value))

    @property
    def history_end(self) -> pd.Timestamp:
        """The exclusive observation end and default final-test extraction cutoff."""
        assert self.history_months is not None
        return self.history_start + pd.DateOffset(months=self.history_months)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with Path(path).open(encoding="utf-8") as file:
            values = yaml.safe_load(file)
        if values is None:
            values = {}
        if not isinstance(values, dict):
            raise ValueError("Configuration must be a YAML mapping")
        return cls(**values)
