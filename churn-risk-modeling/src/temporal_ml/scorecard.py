"""Train-only, monotone WoE scorecard with exact and integer activation points."""

from dataclasses import asdict
from math import ceil, floor
from typing import Any

import numpy as np
from scipy.special import expit, logit, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import FeatureContract, VenueReference

FACTOR = 10.0 / np.log(2.0)


def round_point(v):
    return int(np.sign(v) * floor(abs(v) + 0.5))


def _merge(initial, increasing):
    blocks = [b.copy() for b in initial]
    i = 0
    while i + 1 < len(blocks):
        left, right = blocks[i : i + 2]
        odds_left = (left["pos"] + 0.5) / (left["count"] - left["pos"] + 0.5)
        odds_right = (right["pos"] + 0.5) / (right["count"] - right["pos"] + 0.5)
        if odds_left > odds_right if increasing else odds_left < odds_right:
            blocks[i : i + 2] = [
                {
                    "through": right["through"],
                    "count": left["count"] + right["count"],
                    "pos": left["pos"] + right["pos"],
                }
            ]
            i = max(0, i - 1)
        else:
            i += 1
    dev = 0.0
    for b in blocks:
        p = b["pos"] / b["count"]
        dev -= 2 * (xlogy(b["pos"], p) + xlogy(b["count"] - b["pos"], 1.0 - p))
    return blocks, dev


def _feature(series, y, floor_count, category, seed):
    obs = series.notna().to_numpy()
    if obs.sum() < floor_count:
        return None
    seen = series[obs]
    target = y[obs]
    ranks = {}
    pooled = None
    if category:
        frequency = seen.value_counts()
        rare = set(frequency[frequency < floor_count].index)
        # Integer group IDs keep all business strings distinct from the rare pool.
        group = {s: i for i, s in enumerate(sorted(set(seen) - rare), start=1)}
        ids = np.array([group.get(s, 0) for s in seen])
        order = sorted(
            np.unique(ids),
            key=lambda i: ((target[ids == i].sum() + 0.5) / ((ids == i).sum() + 1), i),
        )
        ordinal = {g: i for i, g in enumerate(order)}
        ranks = {s: ordinal[group.get(s, 0)] for s in sorted(set(seen))}
        pooled = ordinal.get(0)
        values = np.array([ranks[s] for s in seen], dtype=float)
    else:
        values = seen.to_numpy(dtype=float)
    tree = DecisionTreeClassifier(
        max_leaf_nodes=3, min_samples_leaf=floor_count, random_state=seed
    ).fit(values[:, None], target)
    edges = np.sort(tree.tree_.threshold[tree.tree_.children_left != -1])
    idx = np.searchsorted(edges, values.astype(np.float32), side="left")
    initial = [
        {"through": i, "count": int((idx == i).sum()), "pos": int(target[idx == i].sum())}
        for i in range(len(edges) + 1)
    ]
    up, dup = _merge(initial, True)
    down, ddown = _merge(initial, False)
    inc = dup <= ddown
    blocks = up if inc else down
    cuts = [float(edges[b["through"]]) for b in blocks[:-1]]
    bins = [{"kind": "ordinary", "count": b["count"], "positive": b["pos"]} for b in blocks]
    bins.append({"kind": "missing", "count": int((~obs).sum()), "positive": int(y[~obs].sum())})
    total_pos = int(y.sum())
    iv = 0.0
    for b in bins:
        dp = (b["positive"] + 0.5) / (total_pos + 0.5 * len(bins))
        dn = (b["count"] - b["positive"] + 0.5) / (len(y) - total_pos + 0.5 * len(bins))
        b.update(woe=float(np.log(dp / dn)), fraction=b["count"] / len(y))
        iv += (dp - dn) * b["woe"]
    return {
        "name": series.name,
        "categorical": category,
        "ranks": ranks,
        "unseen_rank": pooled,
        "cuts": cuts,
        "bins": bins,
        "increasing": bool(inc),
        "iv": float(iv),
    }


def _lookup(f, x, key):
    series = x[f["name"]]
    if f["categorical"]:
        values = series.map(f["ranks"]).astype(float)
        if f["unseen_rank"] is not None:
            values = values.fillna(f["unseen_rank"])
    else:
        values = series.astype(float)
    a = values.to_numpy(dtype=np.float32, na_value=np.nan)
    ids = np.searchsorted(f["cuts"], a, side="left")
    result = np.array([f["bins"][i][key] for i in ids], dtype=float)
    result[np.isnan(a)] = 0.0  # Neutral genuinely unseen category without a rare training pool.
    result[series.isna().to_numpy()] = f["bins"][-1][key]
    return result


def fit_scorecard(x, y, contract: FeatureContract, C, seed):
    contract.validate(x)
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(x) or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("Scorecard requires aligned targets and both classes")
    floor_count = ceil(0.05 * len(y))
    reference = VenueReference.fit(x, contract)
    augmented = reference.transform(x)
    eligible = []
    for n in augmented.columns:
        f = _feature(augmented[n], y, floor_count, n in contract.categorical, seed)
        if f is not None and f["iv"] > 0 and len(np.unique(_lookup(f, augmented, "woe"))) > 1:
            eligible.append(f)
    eligible.sort(key=lambda f: (-f["iv"], f["name"]))
    selected = eligible[:6]
    reference_log_odds = float(logit(y.mean()))
    intercept = reference_log_odds
    if selected:
        design = np.column_stack([_lookup(f, augmented, "woe") for f in selected])
        model = LogisticRegression(
            C=C, solver="lbfgs", max_iter=5000, random_state=seed, tol=1.0e-4
        ).fit(design, y)
        intercept = float(model.intercept_[0])
        for f, beta in zip(selected, model.coef_[0], strict=True):
            f["coefficient"] = float(beta)
            for b in f["bins"]:
                points = float(FACTOR * beta * b["woe"])
                b.update(exact_points=points, integer_points=round_point(points))
    base = 50.0 + FACTOR * (intercept - reference_log_odds)
    state: dict[str, Any] = {
        "venue_reference": asdict(reference),
        "features": selected,
        "intercept": intercept,
        "reference_log_odds": reference_log_odds,
        "reference_odds": float(np.exp(reference_log_odds)),
        "exact_base": float(base),
        "integer_base": round_point(base),
        "min_ordinary_support": floor_count,
        "optimizer_rows": len(y),
        "smoothing": 0.5,
        "C": C,
        "eligible_iv": [[f["name"], f["iv"]] for f in eligible],
    }
    error = card_scores(state, x)["probability_error"]
    state["training_rounding_error"] = {
        "mean_absolute": float(np.mean(abs(error))),
        "maximum_absolute": float(np.max(abs(error))),
    }
    return state


def card_scores(state, x):
    x = VenueReference(**state["venue_reference"]).transform(x)
    log_odds = np.full(len(x), state["intercept"], dtype=float)
    integer = np.full(len(x), state["integer_base"], dtype=int)
    for f in state["features"]:
        log_odds += f["coefficient"] * _lookup(f, x, "woe")
        integer += _lookup(f, x, "integer_points").astype(int)
    p = expit(log_odds)
    exact = 50.0 + FACTOR * (log_odds - state["reference_log_odds"])
    recovered = expit(state["reference_log_odds"] + (integer - 50.0) / FACTOR)
    return {
        "probability": p,
        "exact_points": exact,
        "integer_points": integer,
        "rounded_probability": recovered,
        "probability_error": recovered - p,
    }
