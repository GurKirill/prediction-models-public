"""Calendar roles and chronological, label-mature development partitions."""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from .config import Config, utc_series

_WINDOWS = {
    "activation": {
        "quick": ((2, 16), (19, 24), (19, 21), (24, 24), (27, 28)),
        "medium": ((2, 22), (25, 30), (25, 27), (30, 30), (33, 34)),
        "full": ((2, 30), (33, 38), (33, 35), (38, 38), (41, 46)),
    },
    "churn": {
        "quick": ((7, 17), (20, 24), (20, 21), (23, 24), (27, 28)),
        "medium": ((7, 22), (25, 29), (25, 26), (28, 29), (32, 34)),
        "full": ((7, 32), (35, 40), (35, 36), (39, 40), (43, 46)),
    },
}
_ROLES = ("development", "calibration_refit", "calibration_fit", "calibration_check", "test")


@dataclass(frozen=True)
class Fold:
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    label_as_of: pd.Timestamp
    validation_label_as_of: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp


@dataclass(frozen=True)
class LabelBlock:
    indices: tuple[int, ...]
    label_as_of: pd.Timestamp
    row_start: pd.Timestamp
    row_end: pd.Timestamp


def _project(project):
    if project in {"activation", "onboarding", "onboarding-health-score"}:
        return "activation"
    if project in {"churn", "churn-risk-modeling"}:
        return "churn"
    raise ValueError(f"Unknown temporal project {project!r}")


def _window(config, first, last):
    return (
        config.history_start + pd.DateOffset(months=first - 1),
        config.history_start + pd.DateOffset(months=last),
    )


def _calendar(config, project):
    months = dict(zip(_ROLES, _WINDOWS[project][config.mode], strict=True))
    overrides = config.calendars.get(project, {})
    unknown = set(overrides) - set(_ROLES)
    if unknown:
        raise ValueError(f"Unknown calendar roles: {sorted(unknown)}")
    months.update(overrides)
    for name, window in months.items():
        if (
            len(window) != 2
            or any(type(month) is not int for month in window)
            or not 1 <= window[0] <= window[1] <= config.history_months
        ):
            raise ValueError(f"Invalid {project} month window for {name}: {window}")
    dev, cal, fit, check, test = [months[name] for name in _ROLES]
    if not dev[1] < cal[0] <= fit[0] <= fit[1] < check[0] <= check[1] <= cal[1] < test[0]:
        raise ValueError(f"Calendar roles overlap or are out of order for {project}")
    return months


def _times(rows, project, config):
    cutoff = utc_series(rows.cutoff_ts, midnight=True).reset_index(drop=True)
    if project == "churn":
        if cutoff.dt.day.ne(1).any():
            raise ValueError("Churn snapshots must be the first day of a UTC month")
        role_date = cutoff
        maturity = cutoff + pd.Timedelta(
            days=config.churn_horizon_days + config.churn_grace_days + config.label_lag_days,
        )
    else:
        role_date = utc_series(rows.signup_ts, midnight=True).reset_index(drop=True)
        if not cutoff.eq(role_date + pd.Timedelta(days=config.activation_days)).all():
            raise ValueError("Activation cutoff_ts disagrees with the configured signup age")
        maturity = role_date + pd.Timedelta(
            days=config.activation_outcome_start_day
            + config.activation_outcome_weeks * 7
            + config.label_lag_days,
        )
    if "label_available_at" in rows:
        supplied = utc_series(rows.label_available_at, midnight=True).reset_index(drop=True)
        maturity = maturity.where(maturity.ge(supplied), supplied)
    return role_date, cutoff, maturity


def _positions(mask):
    return tuple(int(idx) for idx in np.flatnonzero(mask.to_numpy()))


def _in_window(dates, start, end):
    return dates.ge(start) & dates.lt(end)


def make_role_splits(rows: pd.DataFrame, config: Config, project: str) -> dict[str, LabelBlock]:
    """Map each policy role to positional indices and its immutable label version."""
    project = _project(project)
    months = _calendar(config, project)
    dates, _, maturity = _times(rows, project, config)
    windows = {name: _window(config, *month) for name, month in months.items()}
    delay = pd.Timedelta(days=config.activation_days if project == "activation" else 0)
    cal_start = windows["calibration_refit"][0] + delay
    check_start = windows["calibration_check"][0] + delay
    test_start = windows["test"][0] + delay
    limits = {
        "development": cal_start,
        "calibration_fit": check_start,
        "calibration_check": test_start,
        "calibration_refit": test_start,
        "test": config.history_end,
    }
    return {
        role: LabelBlock(
            _positions(_in_window(dates, start, end) & maturity.le(limits[role])),
            limits[role],
            start,
            end,
        )
        for role, (start, end) in windows.items()
    }


def make_splits(rows: pd.DataFrame, config: Config, project: str) -> list[Fold]:
    """Use the last admissible three-month development blocks as outer holdouts."""
    project = _project(project)
    dev_first, dev_last = _calendar(config, project)["development"]
    development = make_role_splits(rows, config, project)["development"]
    dates, cutoff, maturity = _times(rows, project, config)
    in_dev = pd.Series(False, index=cutoff.index)
    in_dev.iloc[list(development.indices)] = True
    folds = []
    for end_month in range(dev_last, dev_first + 2, -3):
        start, end = _window(config, end_month - 2, end_month)
        valid = in_dev & _in_window(dates, start, end)
        if not valid.any():
            continue
        freeze = cutoff.loc[valid].min()
        train = in_dev & dates.lt(start) & cutoff.lt(freeze) & maturity.le(freeze)
        if train.any():
            folds.append(
                Fold(
                    _positions(train),
                    _positions(valid),
                    freeze,
                    development.label_as_of,
                    start,
                    end,
                )
            )
        if len(folds) == config.outer_folds:
            break
    return folds[::-1]


@dataclass(frozen=True)
class NestedLeg:
    """Leg zero is always newest, including when reports order legs by time."""

    leg: int
    train: LabelBlock
    objective: LabelBlock
    optimizer: LabelBlock | None
    stop: LabelBlock | None


@dataclass(frozen=True)
class NestedAllocations:
    membership: tuple[tuple[str, int], ...]
    membership_hash: str
    legs: tuple[NestedLeg, ...]


def validate_protocol_folds(config: Config) -> None:
    expected = {"quick": (2, 1), "medium": (3, 2), "full": (4, 2)}[config.mode]
    if (config.outer_folds, config.inner_folds) != expected:
        raise ValueError("Fold override conflicts with the protocol calendar")


def complete_month_end(
    cap: pd.Timestamp, authority: pd.Timestamp, lead_days: int, activation: bool
) -> pd.Timestamp:
    """Exclusive end of the last complete month theoretically mature at authority."""
    latest_role = authority - pd.Timedelta(days=lead_days)
    month = latest_role.replace(day=1)
    if activation and latest_role < month + pd.offsets.MonthEnd(0):
        return min(cap, month)
    return min(cap, month + pd.offsets.MonthBegin(1))


def nominal_outer_splits(
    rows: pd.DataFrame, config: Config, project: str
) -> tuple[tuple[Fold, bool], ...]:
    """Preserve each nominal slot when the legacy API skips an empty holdout."""
    validate_protocol_folds(config)
    project = _project(project)
    dev = make_role_splits(rows, config, project)["development"]
    dates, cutoff, maturity = _times(rows, project, config)
    usable = _in_window(dates, dev.row_start, dev.row_end) & maturity.le(dev.label_as_of)
    actual = {fold.validation_start: fold for fold in make_splits(rows, config, project)}
    delay = pd.Timedelta(days=config.activation_days if project == "activation" else 0)
    slots = []
    assert config.outer_folds is not None
    for n in reversed(range(config.outer_folds)):
        end = dev.row_end - pd.DateOffset(months=3 * n)
        start = end - pd.DateOffset(months=3)
        if start in actual:
            slots.append((actual[start], start >= dev.row_start))
            continue
        valid = usable & _in_window(dates, start, end)
        freeze = cutoff.loc[valid].min() if valid.any() else start + delay
        train = usable & dates.lt(start) & cutoff.lt(freeze) & maturity.le(freeze)
        slots.append(
            (Fold(_positions(train), _positions(valid), freeze, dev.label_as_of, start, end), False)
        )
    return tuple(slots)


def make_nested_allocations(
    rows: pd.DataFrame, config: Config, project: str, parent: Fold | None = None
) -> NestedAllocations:
    """Allocate every nominal block from calendar, eligibility, readiness and raw IDs."""
    validate_protocol_folds(config)
    project = _project(project)
    dev = make_role_splits(rows, config, project)["development"]
    dates, cutoff, maturity = _times(rows, project, config)
    active = project == "activation"
    delay = pd.Timedelta(days=config.activation_days if active else 0)
    lead = config.label_lag_days + (
        config.activation_outcome_start_day + 7 * config.activation_outcome_weeks
        if active
        else config.churn_horizon_days + config.churn_grace_days
    )
    authority = parent.label_as_of if parent is not None else dev.label_as_of
    cap = parent.validation_start if parent is not None else dev.row_end
    indices = parent.train_indices if parent is not None else dev.indices
    allowed = pd.Series(False, index=cutoff.index)
    allowed.iloc[list(indices)] = True
    allowed &= _in_window(dates, dev.row_start, cap) & maturity.le(authority)
    orgs = rows.org_id.reset_index(drop=True)
    if not all(isinstance(o, str) and o.strip() for o in orgs):
        raise ValueError("Organization identity must be a nonempty raw string")
    ordered = sorted(
        set(orgs.loc[allowed]), key=lambda o: (sha256(f"{config.seed}:{o}".encode()).digest(), o)
    )
    members = tuple((org, i % 3) for i, org in enumerate(ordered))
    member_hash = sha256(json.dumps(members, separators=(",", ":")).encode()).hexdigest()
    buckets = orgs.map(dict(members))
    latest = complete_month_end(cap, authority, lead, active)
    width = 1 if config.mode == "quick" else 3
    stride = 3 if config.mode == "full" else 1
    legs = []
    assert config.inner_folds is not None
    for leg in range(config.inner_folds):
        end = latest - pd.DateOffset(months=stride * leg)
        start = end - pd.DateOffset(months=width)
        freeze = start + delay
        objective = allowed & buckets.eq(leg) & _in_window(dates, start, end)
        train = (
            allowed & buckets.ne(leg) & dates.lt(start) & cutoff.lt(freeze) & maturity.le(freeze)
        )
        optimizer = stop = None
        if config.mode == "full":
            stop_end = complete_month_end(start, freeze, lead, active)
            stop_start = stop_end - pd.DateOffset(months=3)
            opt_freeze = stop_start + delay
            stop_bucket = (leg + 1) % 3
            held = train & buckets.eq(stop_bucket) & _in_window(dates, stop_start, stop_end)
            fit = (
                train
                & buckets.ne(stop_bucket)
                & dates.lt(stop_start)
                & cutoff.lt(opt_freeze)
                & maturity.le(opt_freeze)
            )
            stop = LabelBlock(_positions(held), freeze, stop_start, stop_end)
            optimizer = LabelBlock(_positions(fit), opt_freeze, dev.row_start, stop_start)
        legs.append(
            NestedLeg(
                leg,
                LabelBlock(_positions(train), freeze, dev.row_start, start),
                LabelBlock(_positions(objective), authority, start, end),
                optimizer,
                stop,
            )
        )
    return NestedAllocations(members, member_hash, tuple(legs))


def make_inner_splits(
    rows: pd.DataFrame, config: Config, project: str, parent: Fold | None = None
) -> list[Fold]:
    """The ordinary part of each nominal nested allocation, in chronological order."""
    nested = make_nested_allocations(rows, config, project, parent)
    return [
        Fold(
            leg.train.indices,
            leg.objective.indices,
            leg.train.label_as_of,
            leg.objective.label_as_of,
            leg.objective.row_start,
            leg.objective.row_end,
        )
        for leg in reversed(nested.legs)
    ]
