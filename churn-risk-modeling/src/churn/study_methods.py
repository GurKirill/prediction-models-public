"""Check the five development blocks, select logistic C and fit calibration on later data."""

from dataclasses import asdict
from statistics import mean
from typing import cast
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from temporal_ml.calibration_math import (
    CalibrationRows,
    InputKind,
    select_calibration_map,
    refit_calibration_map,
)
from temporal_ml.dataset import _row_keys, key_digest
from temporal_ml.metrics import evaluate_predictions
from temporal_ml.models import RecipeSpec, fit_recipe
from temporal_ml.policy import Policy, LOG_LOSS_EPSILON
from .modeling import churn_contract
from .study_data import write

GRID = (0.1, 1.0, 10.0)
FOLDS = (3, 4)
FAMILIES = ("logistic", "recency")


def choose_c(losses):
    eligible = [
        c
        for c in (1.0, 0.1, 10.0)
        if set(losses.get(c, {})) == set(FOLDS) and all(np.isfinite(v) for v in losses[c].values())
    ]
    if not eligible:
        raise ValueError("No C completed both held folds")
    return min(eligible, key=lambda c: mean(losses[c].values()))


def check_support(counts):
    for name in ("train3", "val3", "train4", "val4", "final"):
        threshold = 1 if name.startswith("val") else 2
        if min(counts[name]["neg"], counts[name]["pos"]) < threshold:
            raise ValueError(f"Insufficient class support in {name}")


def preflight(ds, path):
    requests = [
        (f"{prefix}{fold}", ds.request(role, fold=fold))
        for fold in FOLDS
        for prefix, role in (("train", "outer_train"), ("val", "outer_validation"))
    ]
    requests.append(("final", ds.request("final_dev")))
    views, summary = {}, {}
    for name, req in requests:
        physical = ds.resolve(req)
        view = physical.take_evaluable()
        labels = view.metadata
        if (
            not labels.label_available_at.le(req.label_as_of).all()
            or not labels.label_as_of.eq(req.label_as_of).all()
        ):
            raise ValueError(f"Label maturity/authority drift: {name}")
        if (
            _row_keys(view.keys) != view.x.attrs["row_keys"]
            or view.y.attrs["row_keys"] != view.row_keys
        ):
            raise ValueError(f"Misaligned evaluable features/labels: {name}")

        def audits(reads):
            out = []
            for r in reads:
                a = r.audit
                if (
                    a.max_event_ts is not None
                    and a.max_event_ts >= a.cutoff
                    or a.max_ingested_ts is not None
                    and a.max_ingested_ts > a.cutoff
                ):
                    raise ValueError("PIT temporal leak")
                out.append(
                    dict(
                        table=a.table,
                        cutoff=a.cutoff.isoformat(),
                        rows=a.rows,
                        source_rows=a.source_rows,
                        max_event=None if a.max_event_ts is None else a.max_event_ts.isoformat(),
                        max_known=None
                        if a.max_ingested_ts is None
                        else a.max_ingested_ts.isoformat(),
                    )
                )
            return out

        views[name] = view
        summary[name] = dict(
            **physical.counts,
            physical_keys=physical.assigned_hash,
            evaluable_keys=key_digest(view.keys),
            request=req.identity,
            version=view.version,
            row_start=req.row_start.isoformat(),
            row_end=req.row_end.isoformat(),
            label_as_of=req.label_as_of.isoformat(),
            max_maturity=labels.label_available_at.max().isoformat() if len(labels) else None,
            feature_reads=audits(physical.feature_reads),
            label_reads=audits(physical.label_reads),
        )
    write(path, summary)
    check_support(summary)
    for fold in FOLDS:
        train, val = views[f"train{fold}"], views[f"val{fold}"]
        if (
            train.keys.cutoff_ts.max() >= val.keys.cutoff_ts.min()
            or train.request.label_as_of > val.keys.cutoff_ts.min()
        ):
            raise ValueError("Forward validation boundaries overlap")
    return views, summary


def adequate_cal(*roles):
    return all(all(f.loc[f.label.eq(y), "org_id"].nunique() >= 5 for y in (0, 1)) for f in roles)


def metrics(rows):
    def quantity(v, reason=None):
        return {"value": v, "reason": reason}

    cells, aps = [], []
    for cutoff, group in rows.groupby("cutoff_ts", sort=True):
        n1 = int(group.label.sum())
        value = None
        if 0 < n1 < len(group):
            value = float(average_precision_score(group.label.astype(int), group.raw))
            aps.append(value)
        cells.append(
            dict(
                cutoff_ts=str(cutoff),
                n0=len(group) - n1,
                n1=n1,
                rows=len(group),
                ap=quantity(value, None if value is not None else "one_class"),
            )
        )
    prob = len(rows) > 0 and rows.p1.notna().all()
    y = rows.label.to_numpy(dtype=float)
    loss: float | None
    brier: float | None
    if prob:
        p = rows.p1.to_numpy(dtype=float)
        q = np.clip(p, LOG_LOSS_EPSILON, 1 - LOG_LOSS_EPSILON)
        loss = float(np.mean(-y * np.log(q) - (1 - y) * np.log1p(-q)))
        brier = float(np.mean((y - p) ** 2))
    else:
        brier = loss = None
    reason = None if prob else ("empty" if not len(rows) else "rank_only")
    return dict(
        rows=len(rows),
        n0=int(len(y) - y.sum()),
        n1=int(y.sum()),
        prevalence=quantity(float(y.mean()) if len(y) else None, None if len(y) else "empty"),
        log_loss=quantity(loss, reason),
        brier=quantity(brier, reason),
        probability_denominator=len(rows) if prob else 0,
        cells=cells,
        valid_snapshots=len(aps),
        excluded_snapshots=len(cells) - len(aps),
        macro_snapshot_ap=quantity(
            mean(aps) if aps else None, None if aps else "no_two_class_snapshots"
        ),
    )


def fit_model(view, family, c, stage, log):
    contract = churn_contract()
    spec = RecipeSpec(
        "churn",
        contract.registry_digest,
        family,
        7741,
        19,
        stage=stage,
        params={"C": c, "l1_ratio": 0.0} if family == "logistic" else {},
    )
    entry = {
        "spec": asdict(spec),
        "training_request": view.request.identity,
        "training_version": view.version,
    }
    log.append(entry)
    with warnings.catch_warnings(record=True) as events:
        warnings.simplefilter("always")
        try:
            recipe = fit_recipe(spec, view.x, view.y, view.keys, contract)
        except Exception as exc:
            entry["failure"] = repr(exc)
            raise
        finally:
            entry["warnings"] = [
                {"type": e.category.__name__, "message": str(e.message)} for e in events
            ]
    entry.update(
        audit=recipe.audit,
        iterations=recipe.estimator.n_iter_.tolist() if family == "logistic" else [],
    )
    return recipe


def scores(x, labels, recipes):
    rows = labels[["org_id", "cutoff_ts", "label", "label_as_of", "lapse_event_id"]].copy()
    rows.attrs = {}
    if len(rows) and _row_keys(rows) != x.attrs["row_keys"]:
        raise ValueError("Scoring keys differ from resolved labels")
    for name, recipe in recipes.items():
        raw = recipe.predict_raw(x) if len(rows) else np.array([], dtype=float)
        if len(raw) != len(rows) or not np.isfinite(raw).all():
            raise ValueError("Incomplete or nonfinite prediction")
        rows[name] = raw
    return rows


def select(views, dest, log):
    losses: dict[float, dict[int, float]] = {c: {} for c in GRID}
    evaluation = {}
    combined = []
    for fold in FOLDS:
        train = views[f"train{fold}"]
        val = views[f"val{fold}"]
        for family, c in [("logistic", v) for v in GRID] + [("recency", None)]:
            name = f"{family}_{c}_{fold}"
            try:
                model = fit_model(train, family, c, "outer", log)
                rows = scores(val.x, val.metadata, {family: model}).rename(columns={family: "raw"})
                rows["p1"] = rows.raw if family == "logistic" else np.nan
                rows = rows.assign(
                    fold=fold, family=family, C=c, request=val.request.identity, version=val.version
                )
                summary = metrics(rows)
                if family == "logistic":
                    losses[cast(float, c)][fold] = summary["log_loss"]["value"]
                evaluation[name] = summary
                combined.append(rows)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                evaluation[name] = {"failure": repr(exc)}
                if family == "recency":
                    raise
    pd.concat(combined, ignore_index=True).to_parquet(dest / "oof.parquet", index=False)
    write(dest / "comparison.json", evaluation)
    write(dest / "fits.json", log)
    c = choose_c(losses)
    return c, {str(k): mean(v.values()) for k, v in losses.items() if set(v) == set(FOLDS)}


def calibrate(data, reg, models, dest):
    scores_by_role = {}
    proofs = {}
    for role in ("calibration_fit", "calibration_check"):
        x, labels, proof = data.role(role, reg)
        rows = scores(x, labels, models)
        rows.to_parquet(dest / (role + ".parquet"), index=False)
        proof["distinct_orgs_per_class"] = [
            int(rows.loc[rows.label.eq(y), "org_id"].nunique()) for y in (0, 1)
        ]
        scores_by_role[role] = rows
        proofs[role] = proof
    early, check = scores_by_role.values()
    maps = dict.fromkeys(FAMILIES)
    choices = {}
    events = []

    def observed(*args, **kwargs):
        events.append(
            {"args": [str(a) for a in args], "kwargs": {k: str(v) for k, v in kwargs.items()}}
        )

    if adequate_cal(early, check):
        kinds: tuple[InputKind, InputKind] = ("probability", "rank")
        for family, kind in zip(FAMILIES, kinds, strict=True):
            choices[family] = select_calibration_map(
                kind,
                CalibrationRows(early[family], early.label),
                CalibrationRows(check[family], check.label),
                _observer=observed,
            )
        write(dest / "calibration-choice.json", {n: asdict(v) for n, v in choices.items()})
        x, labels, proof = data.role("calibration_refit", reg)
        full = scores(x, labels, models)
        full.to_parquet(dest / "calibration_refit.parquet", index=False)
        proof["distinct_orgs_per_class"] = [
            int(full.loc[full.label.eq(y), "org_id"].nunique()) for y in (0, 1)
        ]
        proofs["calibration_refit"] = proof
        for family, choice in choices.items():
            maps[family] = refit_calibration_map(
                choice, CalibrationRows(full[family], full.label), _observer=observed
            ).final_map
    write(
        dest / "calibration.json",
        dict(
            roles=proofs,
            guard_passed=bool(choices),
            branch="selected_and_refitted" if choices else "insufficient_distinct_orgs",
            map_events=events,
            maps={n: m.to_json() if m else None for n, m in maps.items()},
        ),
    )
    return maps


def _served_decisions(rows):
    n = len(rows)
    unavailable = "empty" if n == 0 else "rank_only" if rows.p1.isna().all() else None
    if unavailable:
        return dict(
            rows=n,
            probability_denominator=0,
            reason=unavailable,
            confusion=None,
            served_positive=None,
            precision=None,
            recall=None,
            f1=None,
        )
    y = rows.label.to_numpy(dtype=int)
    predicted = rows.p1.to_numpy(dtype=float) > 0.5
    tp = int((predicted & (y == 1)).sum())
    fp = int((predicted & (y == 0)).sum())
    fn = int((~predicted & (y == 1)).sum())
    tn = n - tp - fp - fn
    return dict(
        rows=n,
        probability_denominator=n,
        reason=None,
        confusion=dict(tn=tn, fp=fp, fn=fn, tp=tp),
        served_positive=tp + fp,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        undefined={
            name: reason
            for name, den, reason in (
                ("precision", tp + fp, "no_predicted_positives"),
                ("recall", tp + fn, "no_actual_positives"),
                ("f1", 2 * tp + fp + fn, "no_actual_or_predicted_positives"),
            )
            if not den
        },
    )


def _descriptive(cell):
    # Keep the common ranking, probability, calibration and top-k metrics.
    # Recompute threshold counts because the common evaluator uses >= and serving uses >.
    result = {k: v for k, v in cell.items() if k not in ("target", "contact")}
    for name in ("target", "contact"):
        result[name] = {
            k: v
            for k, v in cell[name].items()
            if k in ("counts", "ranking_available", "metrics", "undefined", "calibration")
        }
    return result


def test_metrics(rows, maps, window):
    result = {}
    expected = pd.date_range(window.row_start, window.row_end, freq="MS", inclusive="left")
    for family in FAMILIES:
        r = rows.rename(columns={family: "raw"}).copy()
        mapping = maps[family]
        r["p1"] = (
            mapping.apply(r.raw)
            if mapping and len(r)
            else r.raw
            if family == "logistic"
            else np.nan
        )
        report = metrics(r)
        for cutoff in expected:
            if not r.cutoff_ts.eq(cutoff).any():
                report["cells"].append(
                    dict(
                        cutoff_ts=str(cutoff),
                        n0=0,
                        n1=0,
                        rows=0,
                        ap={"value": None, "reason": "empty"},
                    )
                )
                report["excluded_snapshots"] += 1
        decisions = _served_decisions(r)
        report["served_positive"] = decisions["served_positive"]
        report["strict_decisions"] = {
            "class_one_if": "served_p1 > 0.5",
            "pooled": decisions,
            "folds": [{"fold_id": 1, "metrics": decisions}],
            "snapshots": [
                {"cutoff_ts": t.isoformat(), "metrics": _served_decisions(r.loc[r.cutoff_ts.eq(t)])}
                for t in expected
            ],
        }
        if len(r):
            native = evaluate_predictions(
                r.label.astype(int),
                r.p1 if r.p1.notna().all() else None,
                r.org_id,
                r.cutoff_ts,
                Policy("churn"),
                raw_scores=r.raw,
                fold_ids=[1] * len(r),
                label_as_of=r.label_as_of,
            )
            report["descriptive"] = {
                "pooled": _descriptive(native["pooled"]),
                "folds": [_descriptive(c) for c in native["folds"]],
                "snapshots": [_descriptive(c) for c in native["cutoffs"]],
            }
        result[family] = report
    return result
