"""Prepare the local release or evaluate and read its registered holdout."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
from temporal_ml._artifact_json import encode
from temporal_ml._calibration_roles import resolve_role
from temporal_ml._calibration_store import Window
from temporal_ml._stage_context import registration_record
from temporal_ml.calibration_math import CalibrationMap
from temporal_ml.dataset import SourceIdentity, _row_keys
from temporal_ml.research_freeze import digest

from .cloud_bigquery import CloudConfig, render_queries
from .cloud_export import assert_parity, export_logistic, onnx_predictions, python_predictions
from .cloud_smoke import check_version, run_smoke
from .study_data import checksum, encoded, freeze, leakage_check, open_data, repository, write
from .study_store import (
    amended_request,
    bind,
    initial_registration,
    load_registration,
    owner,
    read_request,
    register,
    reload_model,
    request_for,
    snapshot,
)
from .study_methods import FAMILIES, calibrate, fit_model, preflight, scores, select, test_metrics

ORIGINAL = "sample_v1"


def prepare_sql(directory, version, graph, config):
    queries = render_queries(config, version, graph, purpose="export")
    (directory / "create_model.sql").write_text(queries.import_sql)
    (directory / "predict.sql").write_text(queries.predict_sql)
    return {k: v for k, v in asdict(queries).items() if not k.endswith("sql")}


def parity(recipe, mapping, graph, view):
    features = view.x.iloc[:12].copy()
    keys = view.keys.iloc[:12].copy()
    features.attrs["row_keys"] = _row_keys(keys)
    cases = {}
    for label in ("actual", "reverse", "null_unseen"):
        x, k = features.copy(), keys.copy()
        if label == "reverse":
            x, k = x.iloc[::-1].copy(), k.iloc[::-1].copy()
        if label == "null_unseen":
            x["events_30d"] = x["events_30d"].astype(float)
            x.iloc[0, x.columns.get_loc("events_30d")] = np.nan
            category = recipe.contract.categorical[0]
            x[category] = x[category].astype(object)
            x.iloc[1, x.columns.get_loc(category)] = "__unseen_study__"
        x.attrs["row_keys"] = _row_keys(k)
        expected = python_predictions(recipe, mapping, x, k)
        observed = onnx_predictions(graph, x, k)
        evidence = assert_parity(expected, observed)
        if any(r.label != int(r.probabilities[1] > 0.5) for r in (*expected, *observed)):
            raise ValueError("Decision differs from emitted class-1 probability")
        cases[label] = dict(
            **evidence, python=[asdict(r) for r in expected], onnx=[asdict(r) for r in observed]
        )
    for invalid in (features.iloc[:, ::-1], features.iloc[:, 1:]):
        try:
            onnx_predictions(graph, invalid, keys)
        except ValueError as exc:
            if "ordered" not in str(exc):
                raise
        else:
            raise ValueError("Unordered or missing inputs accepted")
    return cases


def verify_files(directory, release):
    for name, expected in release["files"].items():
        if checksum(directory / name) != expected:
            raise ValueError(f"Release evidence changed: {name}")


def train(root, dest, version, *, retrain=False):
    check_version(version)
    state, store = owner(root)
    if retrain:
        reg = load_registration(state, store)
        original_request, parent = read_request(state, store)
        if version == parent["version"]:
            raise ValueError("Retrain requires a separate version")
    elif version != ORIGINAL or (state / "release.json").exists():
        raise ValueError("Original release already pinned or unexpected initial version")
    if dest.exists():
        raise FileExistsError(f"Immutable version exists: {dest}")
    dest.mkdir(parents=True)
    data = open_data(root)
    frozen = freeze(root, data.manifest)
    write(dest / "freeze.json", frozen)
    ds = data.dev(digest(frozen["protocol"]))
    views, _ = preflight(ds, dest / "preflight.json")
    controls = leakage_check(data, views["val3"])
    write(dest / "leakage.json", controls)
    registration_freeze = frozen
    if retrain:
        amended_request(root, state, store, reg, original_request, parent, frozen)
        # Keep the original DEV ID. Record the source files used for each new snapshot separately.
        registration_freeze = json.loads(
            (root / "models/sample_v1/freeze.json").read_bytes()
        )
    computed = register(data, ds, registration_freeze, controls)
    if retrain:
        if computed != reg or parent["registration_id"] != reg.identity:
            raise ValueError("Retrain inputs no longer match original registration")
    else:
        reg = computed
        initial_registration(state, store, reg)
    write(dest / "registration.json", registration_record(reg))
    if not retrain:
        smoke = run_smoke(dest, "smoke_control", 31)
        smoke_id = smoke.report["artifact_sha256"]
    else:
        smoke_id = parent["smoke_control_sha256"]
    log: list[dict] = []
    c, losses = select(views, dest, log)
    final = views["final"]
    models = {}
    entries = {}
    location = dest / "fitted" if retrain else store.fitted_root
    for name in FAMILIES:
        fitted = fit_model(final, name, c, "refit", log)
        loaded, entry = snapshot(fitted, final, reg, digest(frozen), location, version)
        x = views["val4"].x
        if not np.array_equal(fitted.predict_raw(x), loaded.predict_raw(x)):
            raise ValueError("Fitted reload changed predictions")
        models[name], entries[name] = loaded, entry
        if not retrain:
            cid = entry["content_id"]
            shutil.copytree(location / "objects" / cid, dest / "fitted" / "objects" / cid)
    write(dest / "fits.json", log)
    maps = calibrate(data, reg, models, dest)
    graph = export_logistic(models["logistic"], maps["logistic"])
    (dest / "model.onnx").write_bytes(graph)
    checks = parity(models["logistic"], maps["logistic"], graph, views["val4"])
    write(dest / "parity.json", checks)
    config = CloudConfig.from_json(root / "configs/churn-cloud.example.json")
    sql = prepare_sql(dest, version, graph, config)
    release = dict(
        version=version,
        registration_id=reg.identity,
        freeze_id=digest(frozen),
        dataset_id=ds.identity,
        features_id=ds.feature_identity,
        models=entries,
        selected_C=c,
        mean_fold_log_loss=losses,
        smoke_control_sha256=smoke_id,
        maps={n: m.to_json() if m else None for n, m in maps.items()},
        graph_sha256=sha256(graph).hexdigest(),
        test_window=asdict(reg.roles.test),
        sql=sql,
        cloud_config=asdict(config),
        cloud_status="NOT_RUN",
        future_gcs_allowlist=[
            "model.onnx",
            "scripts/churn_cloud_deploy.py",
            "scripts/churn_cloud_retrain.py",
        ],
        fit_counts={n: sum(e["spec"]["family"] == n for e in log) for n in FAMILIES},
        parent_id=digest(parent) if retrain else None,
    )
    if retrain:
        release["parent_graph_sha256"] = parent["graph_sha256"]
        release["reproduced_graph"] = release["graph_sha256"] == parent["graph_sha256"]
    release["files"] = {
        p.relative_to(dest).as_posix(): checksum(p) for p in sorted(dest.rglob("*")) if p.is_file()
    }
    write(dest / "release.json", release)
    if not retrain:
        req = request_for(store.publish_evidence("bundle", encode(release)), release)
        bind(
            state / "release.json", encoded({"release_id": digest(release), "request": asdict(req)})
        )
    return release


def release_context(root):
    state, store = owner(root)
    reg = load_registration(state, store)
    req, release = read_request(state, store)
    if release["registration_id"] != reg.identity or release["test_window"] != asdict(
        reg.roles.test
    ):
        raise ValueError("Invalid fixed study release binding")
    observed = freeze(root, SourceIdentity(reg.sources))
    return store, reg, amended_request(root, state, store, reg, req, release, observed), release


def final_only():
    root = repository()
    store, reg, request, release = release_context(root)
    verify_files(root / "models" / ORIGINAL, release)

    def evaluate(tx):
        if (tx.registration_id, tx.source_id, tx.window) != (
            reg.identity,
            reg.source_id,
            reg.roles.test,
        ):
            raise ValueError("Unexpected held-out transaction")
        data = open_data(root)
        if data.manifest.tables != reg.sources:
            raise ValueError("Changed registered TEST source")
        models = {n: reload_model(store.fitted_root, release["models"][n]) for n in FAMILIES}
        maps = {
            n: CalibrationMap.from_json(s) if s is not None else None
            for n, s in release["maps"].items()
        }
        window = Window("test", **asdict(tx.window))
        role = resolve_role(data.source, data.cfg, data.target, window, {}, tx.registration_id)
        x, labels, proof = data.cohort(role)
        rows = scores(x, labels, models)
        metrics = test_metrics(rows, maps, reg.roles.test)
        for family in FAMILIES:
            mapping = maps[family]
            if mapping is not None and len(rows):
                rows[family + "_p1"] = mapping.apply(rows[family])
            elif family == "logistic":
                rows[family + "_p1"] = rows[family]
            else:
                continue
            rows[family + "_label"] = (rows[family + "_p1"] > 0.5).astype(int)
        detail = rows.copy()
        for col in ("cutoff_ts", "label_as_of"):
            detail[col] = detail[col].map(lambda t: t.isoformat())
        amendment_ref = request.dependencies[-1]
        amendment = json.loads(store.read_evidence(amendment_ref))
        record = dict(
            training_freeze=release["freeze_id"],
            execution_freeze=amendment["execution_freeze"],
            amendment_id=amendment_ref.content_id,
            registration=reg.identity,
            request=tx.request_id,
            release=digest(release),
            proof=proof,
            results=metrics,
            rows=detail.astype(object).where(detail.notna(), None).to_dict("records"),
        )
        return (store.publish_evidence("test", encode(record)),)

    store.evaluate_test(reg, request, evaluate)
    return cache_only()


def cache_only():
    store, reg, req, _ = release_context(repository())
    receipt = store.read_test_result(reg, req)
    return json.loads(store.read_evidence(receipt.outputs[0]))


def prepare():
    root = repository()
    return train(root, root / "models" / ORIGINAL, ORIGINAL)


def retrain(output_dir, version):
    root = repository()
    return train(root, Path(output_dir) / version, version, retrain=True)
