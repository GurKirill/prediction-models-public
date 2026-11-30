"""Data-only validation of original ASCII-JSON scopes against the independent DEV gate."""

from dataclasses import asdict, fields
from datetime import timedelta
from hashlib import sha256
import json

from . import _research_origins as orig
from ._artifact_json import clock, encode, integer, keys, require, same, sha, unique_fields
from .dataset import ReadAudit, ScopedRead, _FEATURE_COLUMNS, _digest
from .research_freeze import digest


def legacy(raw):
    require(type(raw) is str and raw.isascii(), "Expected original ASCII JSON")
    data = json.loads(raw, object_pairs_hook=unique_fields)
    encode(data)  # Reject nonfinite values and lone surrogates, including escaped strings.
    require(orig.encoded(data) == raw, "Noncanonical original JSON")
    return data


def fields_of(kind):
    return tuple(field.name for field in fields(kind))


def fields_match(record, expected, label):
    same({k: record[k] for k in expected}, expected, label)


def scientific_context(ctx):
    cfg, reg = ctx.inputs.config, ctx.reg
    contract = {**asdict(reg.feature_contract), "baseline": dict(reg.feature_contract.baseline)}
    return dict(
        selection_design_id=ctx.data["design_id"],
        comparison_draws=cfg.diagnostics["bootstrap"],
        project=reg.project,
        world=reg.world,
        mode=reg.mode,
        data_seed=reg.data_seed,
        training_seed=reg.training_seed,
        target=asdict(reg.target),
        registry=reg.feature_contract.registry_digest,
        contract=digest(contract),
        protocol=reg.protocol_id,
        source=dict(reg.sources),
        dataset=reg.dev_dataset_id,
        freeze=ctx.lineage.freeze,
        parent=ctx.lineage.parent,
        config=reg.config_id,
        trial_budget=cfg.modeling["trials"],
        decisions=ctx.data["selection_decision_ids"],
        calendar=[
            cfg.history_start.isoformat(),
            cfg.history_months,
            cfg.outer_folds,
            cfg.inner_folds,
        ],
        scope="lower_mode_nonrelease",
    )


def _reads(records, sources):
    require(type(records) is list, "Expected historical reads")
    for r in records:
        keys(r, fields_of(ScopedRead))
        a = r["audit"]
        keys(a, fields_of(ReadAudit))
        require(
            a["table"] in sources
            and type(a["columns"]) is list
            and all(type(c) is str for c in a["columns"])
            and len(set(a["columns"])) == len(a["columns"]),
            "Invalid read audit",
        )
        integer(a["rows"])
        integer(a["source_rows"], a["rows"])
        cutoff = clock(a["cutoff"])
        start, end = (clock(r[k]) if r[k] is not None else None for k in ("start", "end"))
        require(start is None or end is None or start <= end, "Invalid read window")
        if a["max_ingested_ts"] is not None:
            require(clock(a["max_ingested_ts"]) <= cutoff, "Read beyond knowledge cutoff")
        if a["max_event_ts"] is not None:
            event = clock(a["max_event_ts"])
            require(
                (a["table"] == "tracking_incidents" or event < cutoff)
                and (start is None or start <= event)
                and (end is None or event < end),
                "Read beyond event window",
            )
        orgs = r["org_ids"]
        require(
            orgs is None
            or (
                type(orgs) is list
                and all(type(k) is str for k in orgs)
                and sorted(set(orgs)) == orgs
            ),
            "Invalid read cohort",
        )
    return records


def ordinary_metadata(ctx):
    frozen = json.loads(ctx.inputs.freeze_container)["inputs"]
    proof = frozen.get("ordinary")
    require(type(proof) is dict, "Missing pinned ordinary feature/runtime proof")
    keys(proof, ("dev_keys", "raw_feature_sha256", "numpy_version"))
    sha(proof["raw_feature_sha256"])
    require(type(proof["numpy_version"]) is str and proof["numpy_version"], "Missing NumPy version")
    require(type(proof["dev_keys"]) is list and proof["dev_keys"], "Missing physical DEV keys")
    return proof


def _global_features(ctx, checks, data, features, population):
    rows = data["dev_keys"]
    calendar = ctx.reg.roles.development
    start, end = clock(calendar.row_start), clock(calendar.row_end)
    delay = timedelta(days=ctx.reg.target.d if ctx.reg.project == "activation" else 0)
    cohorts: dict[str, set[str]] = {}
    for pair in rows:
        require(type(pair) is list and len(pair) == 2, "Malformed physical DEV key")
        org, at = pair
        t = clock(at)
        require(
            type(org) is str
            and org.strip()
            and not any((t.hour, t.minute, t.second, t.microsecond))
            and start <= t - delay < end,
            "Invalid physical DEV key",
        )
        cohort = cohorts.setdefault(at, set())
        require(org not in cohort, "Duplicate physical DEV key")
        cohort.add(org)
    root_id = _digest(
        "allocation-v1",
        8,
        ctx.reg.dev_dataset_id,
        None,
        "dev_root",
        "selection",
        None,
        None,
        calendar.row_start,
        calendar.row_end,
        calendar.label_as_of,
        list(range(len(rows))),
        _digest("row-keys-v1", rows),
        None,
    )
    same(root_id, checks[0]["request"]["parent"], "original physical DEV root")
    for check in checks:
        req = check["request"]
        require(all(i < len(rows) for i in req["positions"]), "Outside original DEV positions")
        same(
            _digest("row-keys-v1", [rows[i] for i in req["positions"]]),
            req["keys_hash"],
            "original DEV allocation positions",
        )
    for read in features:
        audit, orgs = read["audit"], read["org_ids"]
        allowed = cohorts.get(audit["cutoff"])
        require(
            allowed is not None
            and (
                "org_id" not in _FEATURE_COLUMNS[audit["table"]]
                if orgs is None
                else allowed.issuperset(orgs)
            ),
            "Historical feature read exceeds its development prediction cohort",
        )
    contract = {
        **asdict(ctx.reg.feature_contract),
        "baseline": dict(ctx.reg.feature_contract.baseline),
    }
    same(
        _digest(
            "raw-features-v1",
            ctx.reg.project,
            {"tables": ctx.reg.sources},
            contract,
            rows,
            data["raw_feature_sha256"],
            features,
            population,
        ),
        ctx.reg.dev_features_id,
        "registered original raw feature inputs",
    )


def _scopes(raw, ctx, checks, metadata):
    s = raw["source_scopes"]
    keys(s, fields_of(orig.SourceScopes))
    population = _reads(legacy(s["population_reads_json"]), dict(ctx.reg.sources))
    features = _reads(legacy(s["feature_reads_json"]), dict(ctx.reg.sources))
    same(
        [s["feature_scope_id"], s["population_scope_id"]],
        [ctx.reg.dev_features_id, _digest("population-reads-v1", population)],
        "source scopes",
    )
    _global_features(ctx, checks, metadata, features, population)
    rows = {}
    for ks in raw["key_scopes"]:
        keys(ks, fields_of(orig.KeyScope))
        ordered = ks["rows"]
        require(
            type(ordered) is list
            and all(
                type(pair) is list
                and len(pair) == 2
                and type(pair[0]) is str
                and pair[0].strip()
                and clock(pair[1])
                for pair in ordered
            )
            and len(set(map(tuple, ordered))) == len(ordered),
            "Invalid original keys",
        )
        key = _digest("row-keys-v1", ordered)
        require(ks["keys_id"] == key and key not in rows, "Duplicate or changed key scope")
        rows[key] = ordered
    return features, rows


def _proof(proof, check, scopes, features, ctx):
    keys(proof, fields_of(orig.AllocationProof))
    req = check["request"]
    fields_match(
        proof,
        dict(
            request_id=req["identity"],
            parent_request_id=req["parent"],
            assigned_keys_id=check["assigned_hash"],
            evaluable_keys_id=check["evaluable_hash"],
            physical_version=check["version"],
            physical_counts=sorted(check["counts"].items()),
            **{
                k: req[k]
                for k in (
                    "fold",
                    "leg",
                    "role",
                    "purpose",
                    "membership_hash",
                    "label_as_of",
                    "row_start",
                    "row_end",
                )
            },
        ),
        "independent gate allocation",
    )
    sha(proof["evaluable_version"])
    pv = legacy(proof["provenance_json"])
    keys(
        pv,
        (
            "request",
            "version",
            "counts",
            "label_definition",
            "read_scope",
            "label_reads",
            "feature_reads",
        ),
    )
    fields_match(
        pv, dict(request=req, version=check["version"], counts=check["counts"]), "physical proof"
    )
    assigned = scopes[proof["assigned_keys_id"]]
    evaluable = scopes[proof["evaluable_keys_id"]]
    require(
        (assigned == evaluable) == (proof["physical_version"] == proof["evaluable_version"]),
        "Inconsistent physical and evaluable view versions",
    )
    target = ctx.reg.target
    maturity_days = (
        target.horizon + target.grace + target.lag
        if target.project == "churn"
        else target.outcome_start_day + target.outcome_weeks * 7 + target.lag - target.d
    )
    ready, reasons = proof["ready"], proof["reasons"]
    require(
        len(assigned) == len(ready) == len(reasons) == len(req["positions"]),
        "Invalid allocation mask",
    )
    mature = []
    kept = []
    for pair, at, reason in zip(assigned, ready, reasons, strict=True):
        require(
            clock(at) >= clock(pair[1]) + timedelta(days=maturity_days),
            "Readiness precedes target maturity",
        )
        present = clock(at) <= clock(req["label_as_of"])
        require(
            reason in ("immature", "incident", "evaluable") and present == (reason != "immature"),
            "Invalid maturity mask",
        )
        if present:
            mature.append(pair)
        if reason == "evaluable":
            kept.append(pair)
    same(kept, evaluable, "ordered evaluable keys")
    tc = ctx.reg.target
    definition = (
        (
            "activation",
            tc.d,
            tc.lag,
            tc.outcome_start_day,
            tc.outcome_weeks,
            tc.min_active_weeks,
            tc.exclude_incidents,
        )
        if tc.project == "activation"
        else ("churn", tc.horizon, tc.grace, tc.lag)
    )
    same(pv["label_definition"], definition, "target definition")
    _reads(pv["label_reads"], dict(ctx.reg.sources))
    same(
        pv["read_scope"],
        _digest("target-read-scope", req["identity"], mature, pv["label_reads"]),
        "target read scope",
    )
    by_cutoff: dict[str, set[str]] = {}
    for org, at in assigned:
        by_cutoff.setdefault(at, set()).add(org)
    same(
        pv["feature_reads"],
        [
            r
            for r in features
            if (group := by_cutoff.get(r["audit"]["cutoff"]))
            and (r["org_ids"] is None or not group.isdisjoint(r["org_ids"]))
        ],
        "contributing feature reads",
    )
    c = check["counts"]
    same(
        [
            len(evaluable),
            len(set(p[0] for p in evaluable)),
            reasons.count("incident"),
            reasons.count("immature"),
        ],
        [c["evaluable"], c["orgs"], c["incident"], c["immature"]],
        "mask counts",
    )
    same(
        proof["evaluable_counts"],
        sorted({**c, "physical": len(evaluable), "incident": 0, "immature": 0}.items()),
        "evaluable counts",
    )
    return dict(
        request=req["identity"],
        parent=req["parent"],
        role=req["role"],
        fold=req["fold"],
        leg=req["leg"],
        purpose=req["purpose"],
        dataset=req["dataset_identity"],
        config=req["config_digest"],
        protocol=req["protocol_digest"],
        registry=req["registry_digest"],
        target=req["target"],
        source=dict(req["source"]["tables"]),
        label_as_of=req["label_as_of"],
        row_start=req["row_start"],
        row_end=req["row_end"],
        assigned_hash=check["assigned_hash"],
        evaluable_hash=check["evaluable_hash"],
        physical_version=check["version"],
        version=proof["evaluable_version"],
        counts=c,
        read_scope=pv["read_scope"],
    )


class Proofs:
    def __init__(self, raw, ctx, checks):
        keys(raw, ("schema", *fields_of(orig.ResearchOrigins)))
        same(raw["schema"], "research-origins-v1", "original schema")
        same(legacy(raw["context_json"]), scientific_context(ctx), "original research context")
        metadata = ordinary_metadata(ctx)
        self.numpy_version = metadata["numpy_version"]
        features, self.keys = _scopes(raw, ctx, checks, metadata)
        expected = {c["request"]["identity"]: c for c in checks if c["request"]["fold"] is not None}
        self.infos: dict[str, dict] = {}
        self.by_request = {}
        self.by_role = {}
        self.ids = {}
        needed: set[str] = set()
        population: dict[int, tuple] = {}
        for p in raw["allocations"]:
            rid = p["request_id"]
            require(rid in expected and rid not in self.infos, "Unexpected original allocation")
            info = _proof(p, expected[rid], self.keys, features, ctx)
            for pos, pair, ready in zip(
                expected[rid]["request"]["positions"],
                self.keys[p["assigned_keys_id"]],
                p["ready"],
                strict=True,
            ):
                item = (*pair, ready)
                require(population.setdefault(pos, item) == item, "Changed population readiness")
            self.infos[rid], self.by_request[rid] = info, p
            self.by_role[p["role"], p["fold"], p["leg"]] = p
            self.ids[rid] = orig.scope_id("allocation-proof", p)
            needed.update((p["assigned_keys_id"], p["evaluable_keys_id"]))
        require(
            self.infos.keys() == expected.keys() and needed == self.keys.keys(),
            "Incomplete original scopes",
        )
        folds = ctx.inputs.config.outer_folds
        require(len(raw["parents"]) == folds, "Incomplete original parents")
        for i, p in enumerate(raw["parents"], 1):
            keys(p, fields_of(orig.ParentKeys))
            a = self.by_role["outer_train", i, None]
            fields_match(
                p,
                dict(
                    parent_id=a["request_id"],
                    fold=i,
                    row_start=a["row_start"],
                    row_end=a["row_end"],
                    label_as_of=a["label_as_of"],
                    assigned_hash=a["assigned_keys_id"],
                    dataset_id=ctx.reg.dev_dataset_id,
                    feature_scope_id=ctx.reg.dev_features_id,
                    population_scope_id=raw["source_scopes"]["population_scope_id"],
                    source_json=orig.encoded(dict(ctx.reg.sources)),
                    target_json=orig.encoded(asdict(ctx.reg.target)),
                ),
                "original outer parent",
            )
            ordered = self.keys[a["assigned_keys_id"]]
            require(len(p["rows"]) == len(ordered), "Invalid parent rows")
            delay = timedelta(days=ctx.reg.target.d if ctx.reg.project == "activation" else 0)
            for row, pair, ready in zip(p["rows"], ordered, a["ready"], strict=True):
                same(
                    row,
                    dict(
                        org_id=pair[0],
                        cutoff=pair[1],
                        role_date=(clock(pair[1]) - delay).isoformat(),
                        ready=ready,
                    ),
                    "parent readiness and role date",
                )
            seed = ctx.reg.data_seed
            orgs = sorted(
                {k[0] for k in ordered},
                key=lambda org: (sha256(f"{seed}:{org}".encode()).digest(), org),
            )
            members = [[org, j % 3] for j, org in enumerate(orgs)]
            same(p["membership"], members, "original bucket membership")
            member_id = digest(members)
            same(p["membership_hash"], member_id, "parent bucket identity")
            for role in ("inner_train", "objective"):
                same(self.by_role[role, i, 0]["membership_hash"], member_id, "child bucket binding")
        same(
            raw["family_label_as_of"],
            max(a["label_as_of"] for a in raw["allocations"] if a["role"] == "outer_validation"),
            "family clock",
        )
        same(
            raw["selection_max_label_as_of"],
            max(a["label_as_of"] for a in raw["allocations"]),
            "selection clock",
        )
