"""Daily-matrix implementation of the two observed event-window definitions.

Columns are occurrence days; the caller supplies only events visible by that
row's explicit label_as_of. Missing/immature/excluded labels stay nullable.
Event-table reference functions and generated replay comparisons guard parity.
"""

import numpy as np


def _nullable(values, eligible):
    result = np.asarray(values, dtype=int).astype(object)
    result[~np.asarray(eligible, dtype=bool)] = None
    return result


def activation_path_labels(core_days, incident_days, tracking, mature, min_active_weeks):
    days = np.asarray(core_days, dtype=bool)
    covered = np.asarray(incident_days, dtype=bool)
    if days.ndim != 2 or days.shape != covered.shape or days.shape[1] % 7:
        raise ValueError("Expected equal row x complete-week outcome matrices")
    weeks = days.reshape(len(days), days.shape[1] // 7, 7).any(axis=2).sum(axis=1)
    excluded = covered.reshape(len(days), days.shape[1] // 7, 7).sum(axis=2).max(axis=1) >= 3
    return _nullable(
        weeks >= min_active_weeks, np.asarray(mature) & ~(np.asarray(tracking) & excluded)
    )


def churn_path_labels(lapse_days, return_days, horizon, grace, mature):
    lapse = np.asarray(lapse_days, dtype=bool)
    returns = np.asarray(return_days, dtype=bool)
    if lapse.shape != returns.shape or lapse.ndim != 2 or lapse.shape[1] < horizon + grace:
        raise ValueError("Need aligned daily lapse/return matrices through the grace period")
    sums = np.pad(returns.cumsum(axis=1), ((0, 0), (1, 0)))
    # For lapse L, exactly the next grace days can disqualify the lapse.
    recovered = sums[:, 1 + grace : 1 + grace + horizon] > sums[:, 1 : 1 + horizon]
    return _nullable((lapse[:, :horizon] & ~recovered).any(axis=1), mature)
