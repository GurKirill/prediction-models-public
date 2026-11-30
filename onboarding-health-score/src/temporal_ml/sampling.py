"""Fold-local class treatments, reversible neighbour geometry and prior adapters."""

from dataclasses import dataclass
from math import ceil
from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.under_sampling import RandomUnderSampler

from .preprocessing import FeatureContract, numeric_values, tokens, vocabulary

Treatment = Literal["none", "balanced", "under", "over", "smotenc"]
CLIP = 1.0e-15


def correct_probability(native, offset):
    p = np.asarray(native, dtype=float)
    if offset == 0:
        return p.copy()
    return expit(logit(np.clip(p, CLIP, 1 - CLIP)) + offset)


@dataclass
class DistanceProjection:
    contract: FeatureContract
    continuous: tuple
    vocab: dict
    imputer: SimpleImputer
    scaler: StandardScaler

    @classmethod
    def fit(cls, x, contract):
        contract.validate(x)
        continuous = tuple(n for n in contract.numeric if n not in contract.binary)
        if not continuous:
            raise ValueError("SMOTENC needs a continuous dimension")
        values = numeric_values(x, continuous, contract.counts)
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(values)
        scaler = StandardScaler().fit(imp.transform(values))
        return cls(contract, continuous, vocabulary(x, contract.categorical), imp, scaler)

    def transform(self, x):
        values = numeric_values(x, self.continuous, self.contract.counts)
        a = self.scaler.transform(self.imputer.transform(values))
        b = np.isnan(values).astype(int)
        flags = x.loc[:, list(self.contract.binary)].astype(float).fillna(2).to_numpy()
        cat = tokens(x, self.vocab).to_numpy()
        return np.column_stack([a.astype(object), b, flags, cat])

    def inverse(self, projected):
        p = np.asarray(projected)
        n = len(self.continuous)
        values = self.scaler.inverse_transform(p[:, :n].astype(float))
        data = {}
        for i, name in enumerate(self.continuous):
            v = values[:, i].copy()
            if name in self.contract.counts:
                v = np.expm1(v)
            if name in (*self.contract.nonnegative, *self.contract.counts):
                # Only remove inverse-transform floating point noise at the origin.
                v[(v < 0) & (v >= -1.0e-12)] = 0.0
            v[p[:, n + i].astype(float) == 1] = np.nan
            data[name] = v
        cursor = 2 * n
        for name in self.contract.binary:
            v = p[:, cursor].astype(float)
            data[name] = np.where(v == 2, np.nan, v)
            cursor += 1
        for name in self.vocab:
            # Training projection never contains unknown; preserve genuine source strings.
            level = p[:, cursor]
            if any(s != "M" and not (isinstance(s, str) and s.startswith("V")) for s in level):
                raise ValueError("Unrecoverable category in sampled optimizer projection")
            data[name] = pd.array([s[1:] if s != "M" else pd.NA for s in level], dtype="string")
            cursor += 1
        return pd.DataFrame(data, columns=self.contract.columns)


def _violations(rule, x):
    first = x[rule.columns[0]]
    if rule.kind == "required":
        return first.isna()
    if rule.kind == "absent":
        return first.notna()
    if rule.kind == "positive":
        return first.le(0).fillna(False)
    if rule.kind == "missing_flag":
        value = x[rule.columns[1]]
        return first.notna() & (first.eq(1) != value.isna())
    cols = [x[n].astype(float) for n in rule.columns]
    a = cols[0]
    if rule.kind == "sum_constant":
        # Missingness is governed separately. This identity holds on observed operands.
        total = sum(cols)
        return total.notna() & ~np.isclose(total, rule.limit, rtol=0, atol=1.0e-8)
    if rule.kind == "bounded":
        return (a < 0) | (a > rule.limit + 1.0e-8)
    b = cols[1]
    if rule.kind == "not_positive_flag":
        return a.isna() | (a.eq(1) != ~b.gt(0))
    if rule.kind == "same_positive":
        return a.gt(0) != b.gt(0)
    if rule.kind == "sum_eq":
        return ~np.isclose(a, sum(cols[1:]), equal_nan=True, rtol=0, atol=1.0e-8)
    if rule.kind == "value_if_flag":
        return a.eq(1) & ~np.isclose(b, rule.limit, rtol=0, atol=1.0e-8)
    if rule.kind == "log_upper":
        return a > np.log(b.where(b.gt(0))) + 1.0e-8
    if rule.kind == "at_limit_flag":
        return a.eq(1) != np.isclose(b, rule.limit, rtol=0, atol=1.0e-8)
    if rule.kind == "window_value":
        return a.notna() != b.ge(rule.limit)
    if rule.kind == "window_optional":
        return a.notna() & ~b.ge(rule.limit)
    if rule.kind == "window_denominator":
        return a.notna() != (b.ge(rule.limit) & cols[2].gt(0))
    if rule.kind == "catalog_ratio":
        return (a.notna() != b.notna()) | a.lt(1.0 - 1.0e-8)
    if rule.kind == "age_short":
        return a.isna() | (a.eq(1) != ~b.ge(rule.limit))
    if rule.kind == "relative_change":
        prev = cols[2]
        expected = (b - prev).div(prev.where(prev.gt(0)))
        return ~np.isclose(a, expected, equal_nan=True)
    if rule.kind == "incident":
        days = cols[2]
        expected = (b * days.gt(0)).where(days.notna())
        return ~np.isclose(a, expected, equal_nan=True)
    if rule.kind == "present_flag":
        return a.isna() | (a.eq(1) != b.notna())
    if rule.kind == "scaled":
        return ~np.isclose(a, b / rule.limit, equal_nan=True)
    if rule.kind == "le":
        return a > b + 1.0e-8
    if rule.kind == "short_window":
        return a.eq(1) & b.notna()
    if rule.kind == "equal_if_flag":
        return a.eq(1) & ~np.isclose(b, cols[2], equal_nan=True)
    if rule.kind == "unit_circle":
        return ~np.isclose(a * a + b * b, 1.0, atol=1.0e-8)
    if rule.kind == "sum_le":
        return sum(cols[1:]) > a + 1.0e-8
    if rule.kind == "ratio":
        expected = b.div(cols[2].where(cols[2].gt(0)))
        return ~np.isclose(a, expected, equal_nan=True)
    if rule.kind == "zero_flag":
        return a.notna() & b.notna() & (a.eq(1) != b.eq(0))
    if rule.kind == "positive_flag":
        return a.notna() & b.notna() & (a.eq(1) != b.gt(0))
    if rule.kind == "above_one":
        return a.notna() & (a.eq(1) != b.gt(1))
    raise ValueError(f"Unknown dependency {rule.kind}")


def diagnostics(x, contract, vocab):
    hard = np.zeros(len(x), dtype=bool)
    fractional = hard.copy()
    issues = {}
    for n in contract.counts:
        a = x[n].to_numpy(dtype=float, na_value=np.nan)
        fractional |= np.isfinite(a) & ~np.isclose(a, np.rint(a), atol=1.0e-8, rtol=0)

    def record(key, mask):
        nonlocal hard
        flags = np.asarray(mask, dtype=bool)
        hard |= flags
        issues[key] = int(flags.sum())

    for n in set(contract.nonnegative) | set(contract.counts):
        record(f"negative:{n}", x[n].lt(0).fillna(False))
    for n in contract.binary:
        record(f"binary:{n}", x[n].notna() & ~x[n].isin([0.0, 1.0]))
    for n in vocab:
        record(f"category:{n}", x[n].notna() & ~x[n].isin(vocab[n]))
    for rule in contract.constraints:
        record(f"{rule.kind}:{','.join(rule.columns)}", _violations(rule, x))
    return {
        "rows": len(x),
        "fractional_count_rows": int(fractional.sum()),
        "hard_violation_rows": int(hard.sum()),
        "hard_counts": issues,
    }


@dataclass
class SampledTraining:
    x: pd.DataFrame
    y: np.ndarray
    weights: np.ndarray | None
    audit: dict


def sample_training(x, y, contract, method: Treatment, ratio, seed):
    contract.validate(x)
    y = np.asarray(y)
    if y.ndim != 1 or len(x) != len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Training labels must be aligned binary observations")
    counts = np.bincount(y.astype(int), minlength=2)
    if min(counts) == 0:
        raise ValueError("Both classes are required")
    is_sampled = method in ("under", "over", "smotenc")
    if method not in ("none", "balanced", "under", "over", "smotenc") or (
        ratio not in (0.25, 0.5) if is_sampled else ratio is not None
    ):
        raise ValueError("Unsupported treatment or sampling ratio")
    minor = int(np.argmin(counts))
    major = 1 - minor
    target = counts.copy()
    requested = counts.copy()
    neighbors = None
    if method == "smotenc":
        if counts[minor] < 2:
            raise ValueError("SMOTENC requires at least two minority rows")
        neighbors = min(5, int(counts[minor]) - 1)
    if method == "under":
        requested[major] = ceil(counts[minor] / ratio)
        target[major] = min(counts[major], requested[major])
    elif method in ("over", "smotenc"):
        requested[minor] = ceil(counts[major] * ratio)
        target[minor] = max(counts[minor], requested[minor])
    no_op = np.array_equal(counts, target)
    sx = x.reset_index(drop=True)
    sy = y.copy()
    synthetic = x.iloc[:0]
    if not no_op:
        change = major if method == "under" else minor
        strategy = {change: int(target[change])}
        if method == "smotenc":
            proj = DistanceProjection.fit(x, contract)
            matrix = proj.transform(x)
            cat = list(range(len(proj.continuous), matrix.shape[1]))
            sampler = SMOTENC(
                categorical_features=cat,
                sampling_strategy=strategy,
                random_state=seed,
                k_neighbors=neighbors,
            )
            new, sy = sampler.fit_resample(matrix, y)
            synthetic = proj.inverse(new[len(x) :])
            # Original optimizer rows retain their exact source values.
            sx = pd.concat([sx, synthetic], ignore_index=True)
        else:
            random_sampler = (RandomUnderSampler if method == "under" else RandomOverSampler)(
                sampling_strategy=strategy, random_state=seed
            )
            positions, sy = random_sampler.fit_resample(np.arange(len(x)).reshape(-1, 1), y)
            sx = sx.iloc[positions.ravel()].reset_index(drop=True)
    weights = None
    class_weights = np.ones(2)
    natural = float(y.mean())
    effective = float(sy.mean())
    if method == "balanced":
        class_weights = len(y) / (2 * counts)
        weights = class_weights[y.astype(int)]
        effective = 0.5
    offset = float(
        -np.log(class_weights[1] / class_weights[0])
        if method == "balanced"
        else logit(natural) - logit(effective)
    )
    vocab = vocabulary(x, contract.categorical)
    diag = diagnostics(synthetic, contract, vocab)
    all_rows = diagnostics(sx, contract, vocab)
    audit = {
        "method": method,
        "seed": seed,
        "requested_ratio": ratio,
        "requested_counts": requested.tolist(),
        "achieved_counts": target.tolist(),
        "natural_counts": counts.tolist(),
        "natural_prior": natural,
        "effective_prior": effective,
        "observed_prior": float(sy.mean()),
        "minority_label": minor,
        "achieved_ratio": float(min(target) / max(target)),
        "class_weights": class_weights.tolist(),
        "class_weight_ratio": float(class_weights[1] / class_weights[0]),
        "offset": offset,
        "clip": CLIP,
        "no_op": bool(no_op and is_sampled),
        "k_neighbors": neighbors,
        "synthetic": diag,
        "all_rows": all_rows,
        "release_eligible": not (method == "smotenc" and all_rows["hard_violation_rows"]),
        "approximation": "synthetic_prior" if method == "smotenc" else "none",
    }
    return SampledTraining(sx, np.asarray(sy, dtype=int), weights, audit)
