"""Single-feature development controls. Diagnostic transforms never alter model inputs."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
from numbers import Integral, Real

import numpy as np
import pandas as pd

SIMPLE = {
    "churn": """days_since_any_activity days_since_core_activity days_since_owner_activity
    events_7d events_30d events_90d events_180d active_day_rate_30d area_breadth_30d
    area_entropy_30d subscription_tenure_days latest_activation_age_days prior_payment_failures
    booking_cancellation_rate_30d no_show_rate_30d""".split(),
    "activation": """event_count active_days events_per_day core_event_count core_active_days
    days_to_first_core area_breadth area_entropy checklist_count first_attendance_completed
    known_active_members active_user_ratio last_third_event_share earlier_event_count
    recent_event_count""".split(),
}
KEYS = ["org_id", "cutoff_ts"]
TIE_TOLERANCE = 8 * math.ulp(1.0)
MIN_VALID = 0.8


@dataclass
class ProxyResult:
    summary: dict
    manifest: list[dict]
    candidates: pd.DataFrame
    replicates: pd.DataFrame
    thresholds: pd.DataFrame


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _numeric(series):
    if series.dtype.kind not in "fibu":
        for value in series.dropna():
            if not isinstance(value, (Real, np.bool_)):
                raise ValueError(f"Non-numeric feature {series.name}")
            if isinstance(value, Integral) and int(float(value)) != int(value):
                raise ValueError(f"Lossy numeric feature {series.name}")
    elif series.dtype.kind in "iu" and len(series) and (series.abs() > 2**53).any():
        if any(int(float(v)) != int(v) for v in series.dropna()):
            raise ValueError(f"Lossy numeric feature {series.name}")
    values = series.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if np.isinf(values).any():
        raise ValueError(f"Infinite feature {series.name}")
    return values


def prepare_manifest(features, registry, project):
    """Freeze panel-independent levels, fills and candidate identities without labels."""
    if project not in SIMPLE:
        raise ValueError("Unknown project")
    registry = list(registry)
    names = [d.name for d in registry]
    if (
        list(features.columns) != names
        or len(set(names)) != len(names)
        or any(
            d.role != "production"
            or d.name
            in {*KEYS, "label", "weight", "probability", "label_as_of", "original_stratum"}
            for d in registry
        )
    ):
        raise ValueError("Require exactly the ordered production registry")
    if not set(SIMPLE[project]).issubset(names):
        raise ValueError("Missing prespecified simple probe")
    probes: list[dict] = []

    def add(feature, kind, *, fill=None, level=None):
        probes.append(
            dict(
                candidate_id=len(probes),
                feature=feature,
                kind=kind,
                level=level,
                fill=fill,
                simple=kind == "numeric" and feature in SIMPLE[project],
            )
        )

    for entry in registry:
        col = features[entry.name]
        if entry.dtype == "float64":
            values = _numeric(col)
            valid = values[~np.isnan(values)]
            k = (len(valid) - 1) // 2
            fill = float(np.partition(valid, k)[k]) if len(valid) else 0.0
            add(entry.name, "numeric", fill=fill)
        elif entry.dtype == "string":
            observed = col.dropna().unique()
            if not all(isinstance(v, str) for v in observed):
                raise ValueError(f"Non-string level in {entry.name}")
            if not len(observed):
                add(entry.name, "constant", fill=0.0)
            for level in sorted(observed):
                add(entry.name, "level", level=level)
        else:
            raise ValueError(f"Unsupported registry dtype {entry.dtype}")
        add(entry.name, "missing")
    if sum(item["simple"] for item in probes) != 15:
        raise ValueError("Require fifteen numeric simple probes")
    return probes


def _probe_values(features, item):
    series = features[item["feature"]]
    if item["kind"] == "numeric":
        x = _numeric(series)
        x[np.isnan(x)] = item["fill"]
        return x
    if item["kind"] == "constant":
        return np.zeros(len(series))
    if item["kind"] == "level":
        return series.eq(item["level"]).fillna(False).to_numpy(dtype=float)
    return series.isna().to_numpy(dtype=float)


def _copies(org, seed, n):
    if type(n) is not int or n < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Require positive replicate count and nonnegative seed")
    keys, cluster = np.unique(org, return_inverse=True)
    size = len(keys)
    copies = np.ones((n + 1, size), dtype=np.min_scalar_type(max(1, size)))
    rng = np.random.default_rng(seed)
    for draw in copies[1:]:
        if size:
            draw[:] = np.bincount(rng.integers(0, size, size), minlength=size)
    return cluster, copies


def _cells(y, cell):
    coverage = []
    usable = []
    for key in np.unique(cell):
        idx = np.flatnonzero(cell == key)
        p = int(y[idx].sum())
        coverage.append(
            dict(
                cell=str(key),
                rows=len(idx),
                positive=p,
                negative=len(idx) - p,
                usable=0 < p < len(idx),
            )
        )
        if 0 < p < len(idx):
            usable.append(idx)
    return coverage, usable


def _signed_ranks(rank, y, weight, cluster, copies, cells):
    if not cells:
        return np.full(len(copies), np.nan)
    signed = np.zeros(len(copies))
    for idx in cells:
        ordered = idx[np.argsort(rank[idx], kind="stable")]
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(rank[ordered]))]
        w = weight[ordered]
        positive = y[ordered].astype(bool)
        # Per-class scaling is AUC invariant. Natural and realized-stratum weights
        # reduce to unit counts exactly, including the two actual project panels.
        if np.max(w) > 2.0**256 or np.min(w) < 2.0**-256:
            signed += _wide_cell(w, positive, starts, cluster[ordered], copies)
            continue
        pos_w = np.where(positive, w / w[positive].max(), 0.0)
        neg_w = np.where(~positive, w / w[~positive].max(), 0.0)
        for start in range(0, len(copies), 24):
            batch = copies[start : start + 24, cluster[ordered]]
            p = np.add.reduceat(batch * pos_w, starts, axis=1)
            n = np.add.reduceat(batch * neg_w, starts, axis=1)
            below = np.zeros_like(n)
            np.cumsum(n[:, :-1], axis=1, out=below[:, 1:])
            pairs = p.sum(axis=1) * n.sum(axis=1)
            wins = (p * (below + 0.5 * n)).sum(axis=1)
            signed[start : start + len(batch)] += np.divide(
                wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0
            )
    return signed / len(cells)


def _wide_cell(weights, positive, starts, org, copies):
    # Apple ARM longdouble may have binary64 range. Decimal keeps subnormal
    # class weights and their products without a platform-specific exponent.
    with localcontext() as ctx:
        ctx.prec = 48
        w = [Decimal.from_float(float(v)) for v in weights]
        out = []
        for multiplicity in copies:
            neg = pos = wins = Decimal(0)
            for left, right in zip(starts, [*starts[1:], len(w)], strict=True):
                p = n = Decimal(0)
                for i in range(left, right):
                    mass = w[i] * int(multiplicity[org[i]])
                    if positive[i]:
                        p += mass
                    else:
                        n += mass
                wins += p * (neg + n / 2)
                neg += n
                pos += p
            out.append(float(wins / (neg * pos)) if neg and pos else np.nan)
        return np.asarray(out)


def rank_draws(score, y, weight, org, cell, seed, replicates):
    """Signed point followed by signed cluster draws, fixed two-class cells."""
    score = _numeric(pd.Series(score))
    weight = _numeric(pd.Series(weight))
    y, org, cell = map(np.asarray, (y, org, cell))
    if (
        any(v.ndim != 1 or len(v) != len(y) for v in (score, org, cell, weight, y))
        or np.isnan(score).any()
        or not np.isfinite(weight).all()
        or np.any(weight <= 0)
        or not np.isin(y, [0, 1]).all()
        or pd.isna(org).any()
        or pd.isna(cell).any()
    ):
        raise ValueError("Invalid ranking panel vectors")
    cluster, copies = _copies(org, seed, replicates)
    _, ranks = np.unique(score, return_inverse=True)
    return _signed_ranks(ranks, y, weight, cluster, copies, _cells(y, cell)[1])


def _validate_rows(rows):
    if not rows.columns.is_unique or not {*KEYS, "label", "label_as_of"} <= set(rows):
        raise ValueError("Missing or duplicate row metadata")
    if (
        rows[KEYS].isna().any().any()
        or rows.duplicated(KEYS).any()
        or not all(isinstance(v, str) and v for v in rows.org_id)
        or not rows.label.isin([0, 1]).all()
    ):
        raise ValueError("Require unique organization/cutoff and evaluable binary labels")
    for name in ("cutoff_ts", "label_as_of"):
        col = rows[name]
        if (
            not isinstance(col.dtype, pd.DatetimeTZDtype)
            or str(col.dt.tz) != "UTC"
            or col.isna().any()
            or not col.eq(col.dt.normalize()).all()
        ):
            raise ValueError("Require UTC midnight keys and extraction")
    if rows.label_as_of.nunique() > 1 or (rows.cutoff_ts >= rows.label_as_of).any():
        raise ValueError("Expected an immutable later extraction version")


def matched_sample(rows, sample):
    """Verify positional membership, extraction, labels, strata and exact realized IPW."""
    _validate_rows(rows)
    _validate_rows(sample)
    if not {"original_stratum", "weight"} <= set(sample) or sample.weight.isna().any():
        raise ValueError("Sample lacks original strata or weights")
    index = pd.MultiIndex.from_frame(rows[KEYS])
    positions = index.get_indexer(pd.MultiIndex.from_frame(sample[KEYS]))
    if (positions < 0).any():
        raise ValueError("Sample outside evaluable development")
    matched = rows.iloc[positions].reset_index(drop=True)
    s = sample.reset_index(drop=True)
    if (
        not matched.label.eq(s.label).all()
        or not matched.label_as_of.eq(s.label_as_of).all()
        or not s.original_stratum.isin([0, 1]).all()
        or not s.original_stratum.eq(s.label).all()
    ):
        raise ValueError("Sample label, extraction or original stratum mismatch")
    for label in (0, 1):
        mask = s.label.eq(label)
        available = int(rows.label.eq(label).sum())
        selected = int(mask.sum())
        if available and (not selected or not s.loc[mask, "weight"].eq(available / selected).all()):
            raise ValueError("Sample IPW differs from full stratum size / realized selection")
    return positions


def _thresholds(ranks, y, available):
    """Compare exact realized-stratum masses using row counts and rational IPW."""
    pos = np.bincount(ranks[y == 1], minlength=int(ranks.max()) + 1)
    neg = np.bincount(ranks[y == 0], minlength=len(pos))
    P, N = int(pos.sum()), int(neg.sum())
    if not P:
        return []
    wp = Fraction(available[1], P)
    wn = Fraction(available[0], N) if N else Fraction(0)
    hits = []
    for op in (">=", "<="):
        order = np.arange(len(pos))
        if op == ">=":
            order = order[::-1]
        tp_counts = np.cumsum(pos[order])
        fp_counts = np.cumsum(neg[order])
        # Precision >= 9/10 reduces to TP >= 9 FP. Compare Python integers
        # on recall-eligible ties; no cumulative float noise at the boundary.
        for i in np.flatnonzero(tp_counts * 2 >= P):
            t, f = int(tp_counts[i]), int(fp_counts[i])
            if t * wp.numerator * wn.denominator < 9 * f * wn.numerator * wp.denominator:
                continue
            tp, fp = t * wp, f * wn
            hits.append(
                dict(
                    operator=op,
                    rank=int(order[i]),
                    selected_rows=t + f,
                    weighted_mass=float(tp + fp),
                    tp=float(tp),
                    fp=float(fp),
                    positive_mass=available[1],
                    precision=float(tp / (tp + fp)),
                    recall=t / P,
                )
            )
    return hits


def _overall(statuses):
    statuses = set(statuses)
    return (
        "fail"
        if "fail" in statuses
        else ("inconclusive" if not statuses or "inconclusive" in statuses else "pass")
    )


def _panel(features, rows, positions, manifest, panel, project, seed, n, oracle_point, available):
    y = rows.label.to_numpy(dtype=int)
    w = rows.weight.to_numpy(dtype=float) if panel == "sample" else np.ones(len(rows))
    cluster, copies = _copies(rows.org_id.to_numpy(), seed, n)
    cell = rows.cutoff_ts.astype(str).to_numpy() if project == "churn" else np.zeros(len(y), int)
    coverage, cells = _cells(y, cell)
    records = []
    thresholds = []
    draws = []
    by_rank = {}
    for probe in manifest:
        values = _probe_values(features, probe)[positions]
        levels, ranks = np.unique(values, return_inverse=True)
        rank_id = hashlib.sha256(ranks.astype("<i4").tobytes()).hexdigest()
        if rank_id not in by_rank:
            signed = _signed_ranks(ranks, y, w, cluster, copies, cells)
            folded = np.maximum(signed, 1 - signed)
            valid = folded[1:][np.isfinite(folded[1:])]
            low, upper = (
                np.quantile(valid, [0.025, 0.975], method="linear") if len(valid) else (None, None)
            )
            sep = "inconclusive"
            if len(valid) / n >= MIN_VALID:
                sep = "pass" if upper <= oracle_point - 0.03 + TIE_TOLERANCE else "fail"
            hits = _thresholds(ranks, y, available) if len(y) else []
            threshold_status = "fail" if hits else ("pass" if y.any() else "inconclusive")
            point = float(signed[0]) if np.isfinite(signed[0]) else None
            direction = (
                "undefined"
                if point is None
                else ("increasing" if point > 0.5 else ("decreasing" if point < 0.5 else "tied"))
            )
            record = dict(
                signed_auc=point,
                folded_auc=float(folded[0]) if point is not None else None,
                direction=direction,
                lower=low,
                upper=upper,
                valid_draws=len(valid),
                total_draws=n,
                undefined_draws=n - len(valid),
                separation=sep,
                threshold_status=threshold_status,
                status=_overall([sep, threshold_status]),
            )
            by_rank[rank_id] = record, hits
            draws.append(
                pd.DataFrame(
                    dict(
                        panel=panel,
                        rank_id=rank_id,
                        replicate=np.arange(1, n + 1),
                        signed_auc=signed[1:],
                        folded_auc=folded[1:],
                    )
                )
            )
        record, hits = by_rank[rank_id]
        identity = dict(panel=panel, rank_id=rank_id, **probe)
        records.append({**identity, **record, "legal_thresholds_per_direction": len(levels)})
        for hit in hits:
            thresholds.append({**identity, **hit, "threshold": float(levels[hit["rank"]])})
    summary = dict(
        rows=len(y),
        organizations=len(np.unique(cluster)),
        cells=coverage,
        original_two_class_cells=len(cells),
        unique_ranks=len(by_rank),
        status=_overall(r["status"] for r in records),
        simple_status=_overall(r["status"] for r in records if r["simple"]),
        failures=[r["candidate_id"] for r in records if r["status"] == "fail"],
        inconclusive=[r["candidate_id"] for r in records if r["status"] == "inconclusive"],
    )
    return summary, records, draws, thresholds


def screen_proxies(
    full_features, full_rows, sample, registry, oracle_point, project, seed, replicates
):
    """Score every production probe on both panels, using aligned full row positions."""
    manifest = prepare_manifest(full_features, registry, project)
    if (
        not 0 <= oracle_point <= 1
        or len(full_features) != len(full_rows)
        or not full_features.index.equals(full_rows.index)
    ):
        raise ValueError("Invalid oracle point or unaligned full features")
    if project == "churn" and not full_rows.cutoff_ts.dt.day.eq(1).all():
        raise ValueError("Churn requires monthly cutoffs")
    sample_pos = matched_sample(full_rows, sample)
    available = [int(full_rows.label.eq(v).sum()) for v in (0, 1)]
    panels = {}
    candidates = []
    draws = []
    thresholds = []
    for name, positions, rows in (
        ("full", np.arange(len(full_rows)), full_rows),
        ("sample", sample_pos, sample),
    ):
        panels[name], records, series, hits = _panel(
            full_features,
            rows,
            positions,
            manifest,
            name,
            project,
            seed,
            replicates,
            oracle_point,
            available,
        )
        candidates.extend(records)
        draws.extend(series)
        thresholds.extend(hits)
    full_fail = set(panels["full"]["failures"])
    sample_fail = set(panels["sample"]["failures"])
    disagreement = any(
        full[k] != sampled[k]
        for full, sampled in zip(
            candidates[: len(manifest)], candidates[len(manifest) :], strict=True
        )
        for k in ("separation", "threshold_status")
    )
    summary = dict(
        schema_version=1,
        threshold_rule="both directions, one pooled legal threshold with whole ties",
        threshold_precision_minimum=0.9,
        threshold_recall_minimum=0.5,
        percentile_method="linear",
        bootstrap_rng="NumPy PCG64",
        numpy_version=np.__version__,
        full_only_failures=sorted(full_fail - sample_fail),
        sample_only_failures=sorted(sample_fail - full_fail),
        project=project,
        oracle_point=float(oracle_point),
        separation_boundary=float(oracle_point - 0.03),
        absolute_tolerance=TIE_TOLERANCE,
        minimum_valid_fraction=MIN_VALID,
        replicates=replicates,
        seed=seed,
        probe_manifest_sha256=digest(manifest),
        panels=panels,
        full_gate=panels["full"]["status"],
        sample_panel=panels["sample"]["status"],
        panel_disagreement=disagreement,
        status=_overall(p["status"] for p in panels.values()),
    )
    threshold_columns = [
        "panel",
        "rank_id",
        *manifest[0],
        "operator",
        "rank",
        "selected_rows",
        "weighted_mass",
        "tp",
        "fp",
        "positive_mass",
        "precision",
        "recall",
        "threshold",
    ]
    return ProxyResult(
        summary,
        manifest,
        pd.DataFrame(candidates),
        pd.concat(draws, ignore_index=True),
        pd.DataFrame(thresholds, columns=threshold_columns),
    )
