"""Select the model on two fixed DEV folds, save the fitted model and calibrate on later data."""

from dataclasses import asdict
from statistics import mean
from typing import TYPE_CHECKING
import warnings

import numpy as np
import pandas as pd
from temporal_ml.artifacts import (
    FittedProvenance,
    TrainingLineage,
    read_fitted_recipe,
    write_fitted_recipe,
)
from temporal_ml.calibration_math import (
    CalibrationRows,
    refit_calibration_map,
    select_calibration_map,
)
from temporal_ml.dataset import TargetSpec
from temporal_ml.metrics import evaluate_predictions
from temporal_ml.models import RecipeSpec, fit_recipe
from temporal_ml.policy import Policy
from temporal_ml.research_freeze import digest

from .study_data import CONTRACT, DELAY, FOLDS, GRID, cohort, save

if TYPE_CHECKING:
    from temporal_ml.metrics import Json

FAMILIES = ("logistic", "checklist")


def score_metrics(labels, raw, probability, *, keys=None):
    """Score the fixed evaluation group. Record why each unavailable metric is undefined."""
    n = len(labels)
    if len(raw) != n or probability is not None and len(probability) != n:
        raise ValueError("Incomplete score coverage")
    if keys is None:
        keys = pd.DataFrame(
            {
                "org_id": [str(i) for i in range(n)],
                "cutoff_ts": [pd.Timestamp("2021-01-01", tz="UTC")] * n,
            }
        )
    two = len(set(labels)) == 2
    report = {}
    if n:
        report = evaluate_predictions(
            labels,
            probability,
            tuple(keys.org_id),
            tuple(keys.cutoff_ts),
            Policy("activation"),
            raw_scores=raw,
        )["pooled"]["target"]["metrics"]
    result: dict[str, int | dict[str, float | int | str | None]] = dict(
        rows=n,
        positives=int(sum(labels)),
        negatives=int(n - sum(labels)),
        valid_ranking_cells=int(two),
        excluded_ranking_cells=int(not two),
    )
    for metric in ("roc_auc", "brier", "log_loss", "prevalence"):
        reason = None
        if not n:
            reason = "empty"
        elif metric == "roc_auc" and not two:
            reason = "single_class"
        elif metric in ("brier", "log_loss") and probability is None:
            reason = "rank_only"
        result[metric] = dict(
            value=None if reason else report[metric], reason=reason, denominator=0 if reason else n
        )
    return result


def choose_c(losses):
    complete = [
        c
        for c in (1.0, 0.1, 10.0)
        if set(losses.get(c, {})) == set(FOLDS) and np.isfinite(list(losses[c].values())).all()
    ]
    if not complete:
        raise ValueError("No complete two-fold logistic candidate")
    return min(complete, key=lambda c: mean(losses[c].values()))


def check_support(summaries):
    expected = {f"{role}_{fold}" for fold in FOLDS for role in ("outer_train", "outer_validation")}
    if set(summaries) != expected | {"final_dev"}:
        raise ValueError("Incomplete five-block preflight")
    for name, row in summaries.items():
        if not row["time_valid"] or min(row["neg"], row["pos"]) < (
            1 if "validation" in name else 2
        ):
            raise ValueError(f"Preflight failed for {name}")


def preflight(dataset, directory):
    views, summary = {}, {}
    requests = [(role, k) for k in FOLDS for role in ("outer_train", "outer_validation")]
    for role, k in [*requests, ("final_dev", None)]:
        request = dataset.request(role, fold=k)
        block = dataset.resolve(request)
        name = f"{role}_{k}" if k else role
        view = views[name] = block.take_evaluable()
        m = view.metadata
        signup = m.cutoff_ts - DELAY
        audits = block.feature_reads
        valid = (
            m.label_available_at.le(request.label_as_of).all()
            and m.label_as_of.eq(request.label_as_of).all()
            and signup.ge(request.row_start).all()
            and signup.lt(request.row_end).all()
            and all(
                a.audit.max_event_ts is None or a.audit.max_event_ts < a.audit.cutoff
                for a in audits
            )
            and all(
                a.audit.max_ingested_ts is None or a.audit.max_ingested_ts <= a.audit.cutoff
                for a in audits
            )
        )
        summary[name] = block.counts | dict(
            mature=block.counts["physical"] - block.counts["immature"],
            time_valid=bool(valid),
            request=request.identity,
            version=view.version,
            physical_keys=block.assigned_hash,
            evaluable_keys=view.assigned_hash,
            start=request.row_start.isoformat(),
            end=request.row_end.isoformat(),
            authority=request.label_as_of.isoformat(),
            label_read_scope=block.read_scope,
            feature_batches=len(audits),
            label_batches=len(block.label_audits),
            max_label_availability=None if m.empty else m.label_available_at.max().isoformat(),
            min_prediction=None if m.empty else m.cutoff_ts.min().isoformat(),
            max_prediction=None if m.empty else m.cutoff_ts.max().isoformat(),
        )
    for k in FOLDS:
        train, held = views[f"outer_train_{k}"], views[f"outer_validation_{k}"]
        valid = (
            train.keys.cutoff_ts.max() < held.keys.cutoff_ts.min()
            and train.request.label_as_of <= held.keys.cutoff_ts.min()
            and not set(train.keys.org_id).intersection(held.keys.org_id)
        )
        summary[f"outer_train_{k}"]["time_valid"] &= bool(valid)
    save(directory / "preflight.json", summary)
    check_support(summary)
    return views


def fit(view, family, c, stage, attempts):
    params = {"C": c, "l1_ratio": 0.0} if family == "logistic" else {}
    spec = RecipeSpec(
        "activation", CONTRACT.registry_digest, family, 7741, 19, stage=stage, params=params
    )
    attempt = dict(family=family, c=c, stage=stage, allocation=view.request.identity)
    attempts.append(attempt)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = fit_recipe(spec, view.x, view.y, view.keys, CONTRACT)
        except Exception as exc:
            attempt.update(status="FAILED", error=repr(exc))
            raise
        finally:
            attempt["warnings"] = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    attempt.update(
        status="FITTED", iterations=(model.estimator.n_iter_.tolist() if model.estimator else None)
    )
    return model


def compare(views, directory, attempts):
    losses: dict[float, dict[int, float]] = {c: {} for c in GRID}
    reports: dict[str, dict[str, Json]]
    reports, oof = {}, []
    for fold in FOLDS:
        train, held = views[f"outer_train_{fold}"], views[f"outer_validation_{fold}"]
        rows = held.metadata[["org_id", "cutoff_ts", "label", "label_as_of"]].copy()
        rows["fold"], rows["version"] = fold, held.version
        for c in (*GRID, None):
            family = "checklist" if c is None else "logistic"
            name = family if c is None else f"logistic_{c}"
            try:
                model = fit(train, family, c, "outer", attempts)
                raw = model.predict_raw(held.x)
                if not np.isfinite(raw).all() or len(raw) != len(rows):
                    raise ValueError("Incomplete finite prediction")
                metrics = score_metrics(held.y.tolist(), raw, raw if c else None, keys=held.keys)
                rows[name] = raw
                reports.setdefault(name, {})[str(fold)] = metrics
                if c:
                    losses[c][fold] = metrics["log_loss"]["value"]
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                reports.setdefault(name, {})[str(fold)] = {"error": repr(exc)}
                if c is None:
                    raise
        oof.append(rows)
    pd.concat(oof, ignore_index=True).to_csv(directory / "oof.csv", index=False)
    save(directory / "fold-metrics.json", reports)
    save(directory / "dev-attempts.json", attempts)
    return choose_c(losses), {
        name: dict(
            mean_log_loss=(
                None
                if name == "checklist"
                else mean(v["log_loss"]["value"] for v in values.values())
            ),
            mean_roc_auc=mean(v["roc_auc"]["value"] for v in values.values()),
        )
        for name, values in reports.items()
        if set(values) == {"3", "4"} and all("error" not in v for v in values.values())
    }


def snapshot(store, model, view, reg, freeze_id, version):
    req = view.request
    training = TrainingLineage(
        req.identity,
        view.version,
        (req.row_start + DELAY).isoformat(),
        (req.row_end + DELAY).isoformat(),
        req.label_as_of.isoformat(),
    )
    fid = digest([freeze_id, asdict(model.spec), view.version, None, model.audit])
    provenance = FittedProvenance(fid, freeze_id, reg.dev_dataset_id, req.target, training)
    ref = write_fitted_recipe(
        model,
        store.fitted_root,
        expected_contract=CONTRACT,
        provenance=provenance,
        snapshot_key=f"study-{version}-{model.spec.family}",
    )
    state = dict(content_id=ref.content_id, provenance=asdict(provenance))
    return state, load_recipe(store, state)


def load_recipe(store, state):
    raw = state["provenance"].copy()
    raw.update(target=TargetSpec(**raw["target"]), training=TrainingLineage(**raw["training"]))
    cid = state["content_id"]
    return read_fitted_recipe(
        store.fitted_root / "objects" / cid,
        expected_contract=CONTRACT,
        expected_id=cid,
        expected_provenance=FittedProvenance(**raw),
    )


def calibration(access, reg, models, directory):
    proofs, all_rows, selections, events = {}, {}, {}, []
    maps = dict.fromkeys(FAMILIES)

    def score(name):
        part = cohort(access, name, getattr(reg.roles, name), reg.identity)
        labels = part.labels
        scores = {
            f: (m.predict_raw(part.x).tolist() if len(labels) else []) for f, m in models.items()
        }
        counts = [int(labels.loc[labels.label.eq(i), "org_id"].nunique()) for i in (0, 1)]
        proofs[name] = part.proof | {"distinct_organizations_by_class": counts}
        all_rows[name] = {f: CalibrationRows(scores[f], labels.label.tolist()) for f in FAMILIES}
        rows = labels[["org_id", "signup_ts", "cutoff_ts", "label", "label_as_of"]].assign(**scores)
        rows.to_csv(directory / f"{name}-scores.csv", index=False)
        return part

    def observed(role, family):
        def log(status, method, detail=None):
            events.append(
                dict(
                    role=role,
                    family=family,
                    status=status,
                    method=method,
                    detail=asdict(detail) if hasattr(detail, "__dataclass_fields__") else detail,
                )
            )

        return log

    early = "calibration_fit"
    check = "calibration_check"
    score(early)
    check_part = score(check)
    supported = all(min(proofs[r]["distinct_organizations_by_class"]) >= 5 for r in (early, check))
    if supported:
        for f in FAMILIES:
            selections[f] = select_calibration_map(
                "probability" if f == "logistic" else "rank",
                all_rows[early][f],
                all_rows[check][f],
                _observer=observed("select", f),
            )
        save(directory / "map-selections.json", {f: asdict(s) for f, s in selections.items()})
        score("calibration_refit")
        for f, choice in selections.items():
            maps[f] = refit_calibration_map(
                choice, all_rows["calibration_refit"][f], _observer=observed("refit", f)
            ).final_map
    evidence = dict(
        supported=supported,
        roles=proofs,
        events=events,
        fallback=None
        if supported
        else "insufficient distinct organizations; natural logistic and rank-only checklist",
        maps={f: m.to_json() if m else None for f, m in maps.items()},
    )
    save(directory / "calibration.json", evidence)
    return maps, check_part, evidence
