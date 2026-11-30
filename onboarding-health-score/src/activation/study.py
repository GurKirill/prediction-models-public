"""Train and evaluate the onboarding model locally. Only the worker that reserves TEST can open it."""

from dataclasses import asdict, replace
from pathlib import Path
import shutil

import numpy as np
from temporal_ml._artifact_json import decode, encode
from temporal_ml._calibration_state import CalibrationMap
from temporal_ml._stage_context import scientific_test_key
from temporal_ml._stage_records import ArtifactRef
from temporal_ml.research_freeze import digest

from .cloud_delivery import CloudConfig, ExportedModel, prepare_deployment
from .cloud_model import (
    LocalONNX,
    ServingSchema,
    compare_observations,
    export_logistic,
    python_observations,
)
from .cloud_smoke import create_smoke_run
from .study_data import (
    Access,
    CONTRACT,
    MODELS,
    REPORTS,
    ROOT,
    _resolved_cohort,
    file_sha,
    freeze,
    leakage_controls,
    read_json,
    save,
)
from .study_owner import (
    bind_release,
    open_owner,
    owner_dir,
    provision,
    registration,
    request_for,
    test_entries,
    verified_release,
    version_name,
)
from .study_methods import (
    FAMILIES,
    calibration,
    compare,
    fit,
    load_recipe,
    preflight,
    score_metrics,
    snapshot,
)

ORIGINAL = MODELS / "v1"
RETRAIN = MODELS / "v2"


def provision_once():
    frozen = freeze()
    access = Access.open()
    ds = access.development(frozen["protocol"])
    return provision(registration(frozen, access, ds))


def parity(model, mapping, frame, keys, artifact):
    schema = export_logistic(model, artifact, calibration=mapping)
    engine = LocalONNX(artifact, schema)
    order = np.random.default_rng(19).permutation(len(keys))
    evidence = {}
    for name, positions in (("ordered", np.arange(len(keys))), ("shuffled", order)):
        x, k = frame.iloc[positions], keys.iloc[positions]
        reference = python_observations(model, x, k, calibration=mapping)
        output = engine.predict(x, k)
        expected_keys = [(org, ts.isoformat()) for org, ts in k.itertuples(index=False, name=None)]
        if any(
            [(o.org_id, o.cutoff_ts) for o in obs] != expected_keys for obs in (reference, output)
        ):
            raise ValueError("Returned key sequence differs")
        result = compare_observations(reference, output)
        if any(
            o.label != int(o.probabilities[1] > 0.5) for obs in (reference, output) for o in obs
        ):
            raise ValueError("Served decision differs from emitted positive probability")
        evidence[name] = dict(
            **result,
            sequence_sha=digest(expected_keys),
            python=[o.as_record() for o in reference],
            onnx=[o.as_record() for o in output],
        )
    return ExportedModel(artifact, file_sha(artifact), schema), evidence


def study_plan(directory, version, config):
    _, _, release, _ = verified_release(directory, version)
    return prepare_deployment(
        ExportedModel(
            directory / "model.onnx", release["files"]["model.onnx"], ServingSchema(CONTRACT)
        ),
        config,
        version,
    )


CONSUMER_FILES = (
    "src/activation/study.py",
    "src/activation/study_data.py",
    "src/activation/study_methods.py",
)
REVISION_SCOPE = (
    "fixed historical CAL access and static typing of activation metric and attempt records"
)


def verify_revision(training, execution, amendment):
    """Check that the current files differ from the training snapshot only in the three reviewed files."""
    changed = amendment["changes"]
    if set(changed) != set(CONSUMER_FILES) or digest(training) != amendment["training_freeze_id"]:
        raise ValueError("Unrecognized consumer amendment or original training freeze")
    expected = dict(training["code"])
    for name in CONSUMER_FILES:
        before, after = changed[name]["before"], changed[name]["after"]
        if expected.get(name) != before or before == after:
            raise ValueError("Original source differs from the reviewed consumer amendment")
        expected[name] = after
    if (
        digest(training["code"]) != amendment["training_code_id"]
        or digest(expected) != amendment["execution_code_id"]
        or digest(training | {"code": expected}) != digest(execution)
    ):
        raise ValueError("Live source, config, data or runtime differs from the reviewed execution")


def _run(directory, version, parent):
    store, reg = open_owner()
    if (owner_dir() / f"release-{version}.json").exists():
        raise FileExistsError("This version is already bound to the owner")
    entries = test_entries()
    frozen = freeze()
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / "freeze.json", frozen)
    access = Access.open()
    ds = access.development(frozen["protocol"])
    declared = registration(frozen, access, ds)
    if declared != reg:
        if parent is None or replace(declared, code_id=reg.code_id) != reg:
            raise ValueError("Source, development identity, runtime or design changed")
        _, _, original, request = _bound_final(ORIGINAL)
        reviewed = decode(store.read_evidence(request.dependencies[-1]))
        verify_revision(read_json(ORIGINAL / "freeze.json"), frozen, reviewed)
        if original["freeze_id"] != reviewed["training_freeze_id"]:
            raise ValueError("Reviewed execution differs from original release")
    views = preflight(ds, directory)
    last = views["final_dev"]
    save(directory / "leakage.json", leakage_controls(access, last.keys))
    if parent is None:
        smoke = create_smoke_run(directory / "smoke")
        save(directory / "representative.json", read_json(smoke.directory / "smoke.json"))
    attempts: list[dict[str, object]] = []
    selected, metrics = compare(views, directory, attempts)
    states, models = {}, {}
    for family in FAMILIES:
        m = fit(last, family, selected if family == "logistic" else None, "refit", attempts)
        state, restored = snapshot(store, m, last, reg, digest(frozen), version)
        if not np.array_equal(m.predict_raw(last.x), restored.predict_raw(last.x)):
            raise ValueError("Native fitted recipe reload predictions differ")
        states[family], models[family] = state, restored
        shutil.copytree(
            store.fitted_root / "objects" / state["content_id"], directory / "fitted" / family
        )
    save(directory / "fit-attempts.json", attempts)
    maps, cal_probe, cal_report = calibration(access, reg, models, directory)
    frame = cal_probe.x if len(cal_probe.x) else last.x
    keys = cal_probe.labels[["org_id", "cutoff_ts"]] if len(cal_probe.x) else last.keys
    export, checks = parity(
        models["logistic"], maps["logistic"], frame, keys, directory / "model.onnx"
    )
    save(
        directory / "parity.json",
        dict(
            role="calibration_check" if len(cal_probe.x) else "final_dev",
            columns=list(CONTRACT.columns),
            inputs=list(export.schema.inputs),
            batches=checks,
        ),
    )
    config = CloudConfig.from_json(ROOT / "configs/study-cloud.example.json")
    plan = prepare_deployment(export, config, version)
    save(directory / "cloud-plan.json", plan.audit())
    (directory / "create-model.sql").write_text(plan.create_sql)
    (directory / "predict.sql").write_text(plan.predict_sql)
    if test_entries() != entries:
        raise ValueError("The study TEST state changed during offline research")
    inventory = {
        str(p.relative_to(directory)): file_sha(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }
    release = dict(
        version=version,
        registration_id=reg.identity,
        selected_C=selected,
        dev=metrics,
        freeze_id=digest(frozen),
        source_id=reg.source_id,
        models=states,
        maps=cal_report["maps"],
        parent=parent,
        files=inventory,
        cloud="NOT_RUN",
        class_direction="1 = successful repeat attendance",
        decision="1 iff emitted p1 > 0.5",
        test_index_before=entries,
        test_index_after=test_entries(),
    )
    save(directory / "release.json", release)
    ref = bind_release(store, version, release)
    if parent is None:
        request = request_for(store, release, ref)
        save(owner_dir() / "final-request.json", asdict(request))
        save(
            REPORTS / "final-binding.json",
            dict(
                release=ref.content_id,
                request=digest(asdict(request)),
                registration=reg.identity,
                scientific_test_key=scientific_test_key(reg),
            ),
        )
    return dict(
        version=version, release_id=ref.content_id, model_sha=export.sha256, selected_C=selected
    )


def prepare():
    return _run(ORIGINAL, "v1", None)


def retrain(directory=RETRAIN, version="v2"):
    version_name(version)
    if version == "v1":
        raise ValueError("The initial version is immutable")
    _, _, first, ref = verified_release(ORIGINAL, "v1")
    return _run(
        Path(directory),
        version,
        dict(
            release_id=ref.content_id,
            onnx_sha=first["files"]["model.onnx"],
            models={f: s["content_id"] for f, s in first["models"].items()},
        ),
    )


def _bound_final(directory):
    store, reg, release, bundle = verified_release(directory, "v1")
    request = request_for(store, release, bundle)
    pin = read_json(REPORTS / "final-binding.json")
    if pin != dict(
        release=bundle.content_id,
        request=digest(asdict(request)),
        registration=reg.identity,
        scientific_test_key=scientific_test_key(reg),
    ) or encode(read_json(owner_dir() / "final-request-v1-original.json")) != encode(
        asdict(request)
    ):
        raise ValueError("Final request differs from the original binding")
    original_request_id = digest(asdict(request))
    r1_ref = ArtifactRef(**read_json(owner_dir() / "consumer-r1-ref.json"))
    r1 = decode(store.read_evidence(r1_ref))
    previous_request = replace(request, dependencies=(*request.dependencies, r1_ref))
    previous_id = digest(asdict(previous_request))
    if (
        r1 != read_json(REPORTS / "consumer-r1.json")
        or r1["registration_id"] != reg.identity
        or r1["original_request"] != original_request_id
        or encode(read_json(owner_dir() / "final-request-r1.json"))
        != encode(asdict(previous_request))
        or read_json(REPORTS / "final-binding-r1.json")
        != pin
        | {
            "request": previous_id,
            "original_request": original_request_id,
            "amendment": r1_ref.content_id,
        }
    ):
        raise ValueError("R1 predecessor differs from its retained history")
    amendment_ref = ArtifactRef(**read_json(owner_dir() / "consumer-r2-ref.json"))
    reviewed = decode(store.read_evidence(amendment_ref))
    if (
        reviewed != read_json(REPORTS / "consumer-r2.json")
        or reviewed["predecessor"] != {"amendment": r1_ref.content_id, "request": previous_id}
        or reviewed["changes"]["src/activation/study_data.py"]
        != r1["changes"]["src/activation/study_data.py"]
        or reviewed["scope"] != REVISION_SCOPE
        or reviewed["registration_id"] != reg.identity
        or reviewed["scientific_test_key"] != scientific_test_key(reg)
        or reviewed["original_request"] != original_request_id
        or reviewed["training_freeze_id"] != release["freeze_id"]
        or reviewed["training_code_id"] != reg.code_id
        or set(reviewed["changes"]) != set(CONSUMER_FILES)
        or any(
            file_sha(ROOT / name) != reviewed["changes"][name]["after"] for name in CONSUMER_FILES
        )
    ):
        raise ValueError(
            "Consumer amendment differs from the original registration or live access boundary"
        )
    request = replace(request, dependencies=(*request.dependencies, amendment_ref))
    amended_pin = pin | {
        "request": digest(asdict(request)),
        "original_request": original_request_id,
        "amendment": amendment_ref.content_id,
        "predecessor": reviewed["predecessor"],
    }
    if (
        read_json(REPORTS / "final-binding-r2.json") != amended_pin
        or encode(read_json(owner_dir() / "final-request-r2.json")) != encode(asdict(request))
        or encode(read_json(owner_dir() / "final-request.json")) != encode(asdict(request))
    ):
        raise ValueError("Amended final request differs from its independent frozen binding")
    return store, reg, release, request


def _evaluate_both(part, models, maps):
    labels = part.labels
    keys = labels[["org_id", "cutoff_ts"]]
    scores = {}
    rows = keys.copy()
    rows["cutoff_ts"] = rows.cutoff_ts.map(lambda t: t.isoformat())
    rows["label"] = labels.label.astype(int)
    for family, model in models.items():
        raw = model.predict_raw(part.x) if len(labels) else np.empty(0)
        transform = maps[family]
        p = (
            (transform.apply(raw) if len(raw) else np.empty(0))
            if transform
            else (raw if family == "logistic" else None)
        )
        scores[family] = score_metrics(labels.label.tolist(), raw, p, keys=keys)
        rows[f"{family}_raw"] = raw
        if p is not None:
            rows[f"{family}_p1"] = p
            rows[f"{family}_label"] = (p > 0.5).astype(int)
    return dict(
        cohort=part.proof,
        metrics=scores,
        rows=rows.to_dict("records"),
        class_direction="1 = successful repeat attendance",
        cloud="NOT_RUN",
    )


def _final_callback(tx, store, reg, release, execution_code_id):
    if (tx.registration_id, tx.source_id, tx.window, tx.test_key) != (
        reg.identity,
        reg.source_id,
        reg.roles.test,
        scientific_test_key(reg),
    ):
        raise ValueError("Transaction differs from fixed TEST source or window")
    access = Access.open()
    if access.manifest.tables != reg.sources or access.target != load_target(reg):
        raise ValueError("Actual TEST source or target differs from registration")
    part = _resolved_cohort(access, "test", tx.window, reg.identity)
    models = {f: load_recipe(store, s) for f, s in release["models"].items()}
    maps = {f: CalibrationMap.from_json(s) if s else None for f, s in release["maps"].items()}
    result = _evaluate_both(part, models, maps) | dict(
        registration_id=reg.identity,
        request_id=tx.request_id,
        training_code_id=reg.code_id,
        execution_code_id=execution_code_id,
        source_id=reg.source_id,
        window=asdict(tx.window),
    )
    return (store.publish_evidence("test", encode(result)),)


def load_target(reg):
    from temporal_ml.dataset import TargetSpec

    return TargetSpec(**asdict(reg.target))


def final_only(directory=ORIGINAL):
    store, reg, release, request = _bound_final(directory)
    amendment = decode(store.read_evidence(request.dependencies[-1]))
    verify_revision(read_json(directory / "freeze.json"), freeze(), amendment)
    receipt = store.evaluate_test(
        reg,
        request,
        lambda tx: _final_callback(tx, store, reg, release, amendment["execution_code_id"]),
    )
    return dict(receipt=asdict(receipt), result=decode(store.read_evidence(receipt.outputs[0])))


def cached_result(directory=ORIGINAL):
    store, reg, _, request = _bound_final(directory)
    receipt = store.read_test_result(reg, request)
    return dict(receipt=asdict(receipt), result=decode(store.read_evidence(receipt.outputs[0])))
