#!/usr/bin/env python3
"""Build notebook summaries from the verified release files."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json

from churn.study import ORIGINAL, cache_only, release_context, verify_files
from churn.study_data import repository, write
from temporal_ml.research_freeze import digest


def read(path):
    return json.loads(path.read_text())


def publish_study(root):
    _, reg, _, release = release_context(root)
    dest = root / "models" / ORIGINAL
    ret_dir = root / "models/retrain_v1"
    verify_files(dest, release)
    ret = read(ret_dir / "release.json")
    verify_files(ret_dir, ret)
    if ret.get("parent_id") != digest(release):
        raise ValueError("Unexpected retrain lineage")
    cal = read(dest / "calibration.json")
    comp = read(dest / "comparison.json")
    pre = read(dest / "preflight.json")
    fits = read(dest / "fits.json")
    out = dict(
        study="World A synthetic churn",
        source=read(root / "models/source.json"),
        protocol=reg.protocol_id,
        freeze_id=release["freeze_id"],
        release_id=digest(release),
        registration_id=reg.identity,
        target=asdict(reg.target),
        roles=asdict(reg.roles),
        features=len(reg.feature_contract.columns),
        fit_counts=release["fit_counts"],
        selected_C=release["selected_C"],
        mean_fold_log_loss=release["mean_fold_log_loss"],
        development={
            k: {n: v for n, v in item.items() if n not in ("feature_reads", "label_reads")}
            for k, item in pre.items()
        },
        validation={k: {n: v for n, v in item.items() if n != "cells"} for k, item in comp.items()},
        convergence=[
            dict(
                family=f["spec"]["family"],
                stage=f["spec"]["stage"],
                params=f["spec"]["params"],
                iterations=f["iterations"],
                warnings=f["warnings"],
            )
            for f in fits
        ],
        calibration=dict(
            guard=cal["guard_passed"],
            branch=cal["branch"],
            roles={
                k: {n: v for n, v in item["role"].items() if n != "batches"}
                | {"organizations_per_class": item["distinct_orgs_per_class"]}
                for k, item in cal["roles"].items()
            },
            map_methods={
                k: json.loads(m)["effective_method"] if m is not None else None
                for k, m in cal["maps"].items()
            },
            map_events=cal["map_events"],
        ),
        leakage=read(dest / "leakage.json"),
        model_sha256=release["graph_sha256"],
        model_ids={n: v["content_id"] for n, v in release["models"].items()},
        parity={
            k: {n: v for n, v in item.items() if n not in ("python", "onnx")}
            for k, item in read(dest / "parity.json").items()
        },
        retrain={
            k: ret[k]
            for k in ("version", "parent_id", "graph_sha256", "reproduced_graph", "fit_counts")
        },
        cloud_status=release["cloud_status"],
        sql=release["sql"],
    )
    return out


def publish_test(root):
    store, reg, request, release = release_context(root)
    result = cache_only()
    receipt = store.read_test_result(reg, request)
    if result["release"] != digest(release) or result["registration"] != reg.identity:
        raise ValueError("Cached result differs from the frozen release")
    return {
        k: result[k]
        for k in (
            "registration",
            "release",
            "request",
            "results",
            "proof",
            "training_freeze",
            "execution_freeze",
            "amendment_id",
        )
    } | {
        "receipt": asdict(receipt.reference),
        "evidence": asdict(receipt.outputs[0]),
    }


def publish(root, name):
    directory = root / "reports/study"
    directory.mkdir(parents=True, exist_ok=True)
    report = publish_test(root) if name == "test" else publish_study(root)
    path = directory / (name + ".json")
    write(path, report)
    manifest_path = directory / "manifest.json"
    manifest = read(manifest_path) if manifest_path.exists() else {}
    manifest[path.name] = sha256(path.read_bytes()).hexdigest()
    write(manifest_path, manifest)


def load_reports(root):
    directory = root / "reports/study"
    manifest = read(directory / "manifest.json")

    def load(name):
        key = name + ".json"
        data = (directory / key).read_bytes()
        if sha256(data).hexdigest() != manifest[key]:
            raise ValueError("Presentation asset checksum mismatch: " + key)
        return json.loads(data)

    study = load("study")
    test = load("test") if "test.json" in manifest else publish_test(root)
    if test["release"] != study["release_id"] or test["registration"] != study["registration_id"]:
        raise ValueError("Study and held-out presentation snapshots disagree")
    return study, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", choices=("study", "test", "notebook"))
    record = parser.parse_args().record
    root = repository()
    if record == "notebook":
        import nbformat
        from nbclient import NotebookClient

        path = root / "research/churn.ipynb"
        doc = nbformat.read(path, as_version=4)
        NotebookClient(
            doc, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(root)}}
        ).execute()
        nbformat.write(doc, path)
    else:
        publish(root, record)
