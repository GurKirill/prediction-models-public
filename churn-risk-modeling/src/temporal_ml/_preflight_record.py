"""Strict detached representation of the quick fixture's ordinary DEV checks."""

from dataclasses import asdict, fields
from datetime import timedelta
import json

from ._artifact_json import clock, integer, keys, require, same, sha
from .dataset import BlockCheck, BlockRequest, _digest, _json_default


def capture_checks(preflight):
    return json.loads(json.dumps(preflight.blocks, default=_json_default, allow_nan=False))


def verify_checks(checks, reg, lineage) -> bool:
    require(reg.mode == "quick" and type(checks) is list, "Unknown preflight design")
    schedule: list[tuple[str, int | None, int | None]] = [("final_dev", None, None)]
    schedule.extend(
        (role, fold, None) for fold in (1, 2) for role in ("outer_train", "outer_validation")
    )
    schedule.extend(
        (role, fold, 0) for fold in (1, 2, None) for role in ("inner_train", "objective")
    )
    require(len(schedule) == len(checks), "Incomplete ordinary DEV check inventory")
    parents: dict = {}
    ids: dict = {}
    all_pass = True
    for (role, fold, leg), item in zip(schedule, checks, strict=True):
        keys(item, (f.name for f in fields(BlockCheck)))
        req = item["request"]
        keys(req, (f.name for f in fields(BlockRequest)))
        expected = dict(
            role=role,
            fold=fold,
            leg=leg,
            purpose="selection",
            mode="quick",
            trial_budget=8,
            dataset_identity=reg.dev_dataset_id,
            config_digest=reg.config_id,
            registry_digest=reg.feature_contract.registry_digest,
            protocol_digest=reg.protocol_id,
            source={"tables": reg.sources},
            target=asdict(reg.target),
        )
        same({k: req[k] for k in expected}, expected, "preflight allocation context")
        positions = req["positions"]
        require(
            type(positions) is list and len(set(positions)) == len(positions),
            "Invalid preflight positions",
        )
        for pos in positions:
            integer(pos)
        for name in ("row_start", "row_end", "label_as_of"):
            clock(req[name])
        if leg is not None:
            sha(req["membership_hash"])
        else:
            same(req["membership_hash"], None, "parent membership")
        identity = _digest(
            "allocation-v1",
            8,
            reg.dev_dataset_id,
            sha(req["parent"]),
            role,
            "selection",
            fold,
            leg,
            req["row_start"],
            req["row_end"],
            req["label_as_of"],
            positions,
            sha(req["keys_hash"]),
            req["membership_hash"],
        )
        same(identity, req["identity"], "preflight allocation identity")
        if role == "final_dev":
            same(identity, lineage.parent, "final parent")
            root = req["parent"]
        if leg is None:
            same(req["parent"], root, "development parent")
        else:
            same(req["parent"], ids[fold], "nested parent")
        if role in ("final_dev", "outer_train"):
            parents[fold], ids[fold] = req["row_end"], identity
        same(item["allowed_start"], reg.roles.development.row_start, "allowed start")
        end = (
            parents[fold] if fold is not None and leg is not None else reg.roles.development.row_end
        )
        same(item["allowed_end"], end, "allowed end")
        counts = item["counts"]
        names = [
            "physical",
            "evaluable",
            "neg",
            "pos",
            "orgs",
            "positive_orgs",
            "immature",
            "incident",
        ]
        keys(counts, names + (["lapse_ids"] if reg.project == "churn" else []))
        for count in counts.values():
            integer(count)
        require(
            counts["evaluable"] == counts["pos"] + counts["neg"]
            and counts["physical"] == counts["evaluable"] + counts["incident"] + counts["immature"]
            and counts["physical"] == len(positions)
            and counts["positive_orgs"] <= min(counts["orgs"], counts["pos"])
            and counts["orgs"] <= counts["evaluable"],
            "Inconsistent DEV row counts",
        )
        same(item["assigned_hash"], req["keys_hash"], "assigned keys")
        for k in ("evaluable_hash", "version"):
            sha(item[k])
        if counts["evaluable"]:
            first = clock(item["earliest_feasible_cutoff"])
            delay = timedelta(days=reg.target.d if reg.project == "activation" else 0)
            require(
                clock(req["row_start"]) + delay <= first < clock(req["row_end"]) + delay,
                "Invalid earliest cutoff",
            )
        else:
            same(item["earliest_feasible_cutoff"], None, "empty cutoff")
        same([item["min_class"], item["min_orgs"]], [2, 0], "lower thresholds")
        low = min(counts["pos"], counts["neg"])
        same(item["full_coverage"], counts["orgs"] >= 100 and low >= 20, "full coverage")
        issues = item["issues"]
        require(type(issues) is list, "Invalid check issues")
        expected_issues = []
        if fold is not None and "missing_outer_fold" in issues:
            expected_issues.append("missing_outer_fold")
        if not (
            clock(item["allowed_start"])
            <= clock(req["row_start"])
            < clock(req["row_end"])
            <= clock(end)
        ):
            expected_issues.append("outside_parent_calendar")
        if low < 2:
            expected_issues.append("insufficient_class_count")
        same(issues, expected_issues, "preflight issues")
        same(item["sufficient"], not issues, "block sufficiency")
        all_pass = all_pass and not issues
    return all_pass
