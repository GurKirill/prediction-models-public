"""Verify the quick schedule's original fit, trial, and winning-settings histories."""

from dataclasses import asdict
from hashlib import sha256

from ._artifact_audit import audit_state
from ._artifact_json import encode, keys, number, require, same
from ._research_origins import StudyOrigin, encoded, scope_id
from ._research_proofs import fields_match, fields_of
from .models import RecipeSpec, _check_spec, _parameters, load_manifest
from .preprocessing import FeatureContract
from .research_freeze import digest


def totals(scheduled=0, started=0, completed=0, failed=0, reused=0):
    return dict(
        scheduled=scheduled, started=started, completed=completed, failed=failed, reused=reused
    )


def add_counts(records):
    return {key: sum(r[key] for r in records) for key in totals()}


def _warnings(items):
    require(type(items) is list and all(type(w) is str for w in items), "Invalid warning history")


class History:
    def __init__(self, ctx, proofs):
        self.ctx, self.proofs = ctx, proofs
        fc = ctx.reg.feature_contract
        self.contract = FeatureContract(
            **{**asdict(fc), "baseline": dict(fc.baseline), "constraints": fc.constraints}
        )
        self.manifest = load_manifest()

    def fit(self, fit, family, stage, rid, params, count, issued, *, method="none", ratio=None):
        spec = RecipeSpec(
            self.ctx.reg.project,
            self.contract.registry_digest,
            family,
            self.ctx.reg.data_seed,
            self.ctx.reg.training_seed,
            self.ctx.reg.mode,
            stage,
            "candidate" if stage == "inner_search" and family == "lightgbm" else "fixed",
            count,
            params,
            method,
            ratio,
        )
        success = fit["error"] is None
        keys(
            fit,
            (
                *issued,
                "spec",
                "verification_seconds",
                "training",
                "stop",
                "freeze",
                "error",
                "attempt_id",
                "elapsed_seconds",
                "warnings",
                "native_warning_counts",
                *(("identity", "recipe_identity", "audit") if success else ()),
            ),
        )
        info = self.proofs.infos[rid]
        freeze = self.ctx.lineage.freeze
        fields_match(
            fit,
            dict(
                **issued,
                spec=asdict(spec),
                training=info,
                stop=None,
                freeze=freeze,
                attempt_id=digest(
                    [
                        freeze,
                        asdict(spec),
                        rid,
                        issued.get("trial"),
                        issued.get("leg"),
                        issued.get("settings_origin"),
                    ]
                ),
            ),
            "original fit inputs",
        )
        require(
            number(fit["verification_seconds"]) >= 0 and number(fit["elapsed_seconds"]) >= 0,
            "Invalid fit duration",
        )
        _warnings(fit["warnings"])
        require(
            type(fit["native_warning_counts"]) is dict
            and all(
                type(n) is int and n > 0 and w in fit["warnings"]
                for w, n in fit["native_warning_counts"].items()
            ),
            "Invalid warning counts",
        )
        _check_spec(spec, self.contract, None, self.manifest)
        _parameters(spec, self.manifest)
        if not success:
            require(type(fit["error"]) is str and fit["error"], "Missing fit failure")
            return totals(1, 1, 0, 1)
        audit_state(fit, self.contract)
        audit = fit["audit"]
        ordered = self.proofs.keys[info["evaluable_hash"]]
        c = info["counts"]
        fields_match(
            audit["optimizer"],
            dict(
                rows=len(ordered),
                orgs=c["orgs"],
                class_counts=[c["neg"], c["pos"]],
                key_hash=sha256(encode(ordered)).hexdigest(),
                first_cutoff=min(p[1] for p in ordered),
                last_cutoff=max(p[1] for p in ordered),
            ),
            "optimizer row provenance",
        )
        fields_match(
            fit,
            dict(
                identity=digest([freeze, asdict(spec), info["version"], None, audit]),
                recipe_identity=digest(
                    [asdict(spec), audit["manifest_hash"], audit["contract_hash"]]
                ),
            ),
            "mathematical fit",
        )
        return totals(1, 1, 1)

    def study(self, history, origin, family, fold):
        keys(
            history,
            "family parent fold purpose budget freeze data_seed training_seed objective winner fixed_count counts trials allocations".split(),
        )
        keys(origin, fields_of(StudyOrigin))
        role = self.proofs.by_role
        rid = role["outer_train", fold, None]["request_id"]
        train, held = [role[r, fold, 0]["request_id"] for r in ("inner_train", "objective")]
        budget = self.ctx.inputs.config.modeling["trials"]
        freeze = self.ctx.lineage.freeze
        fields_match(
            history,
            dict(
                family=family,
                parent=rid,
                fold=fold,
                purpose="selection",
                budget=budget,
                freeze=freeze,
                data_seed=self.ctx.reg.data_seed,
                training_seed=19,
                objective="mean across legs of unweighted natural row-mean binary log loss",
                allocations={r: self.proofs.infos[r] for r in (train, held)},
            ),
            "study inputs",
        )
        require(len(history["trials"]) == budget, "Incomplete study trials")
        counts, winners = [], []
        for i, trial in enumerate(history["trials"]):
            keys(trial["params"], self.manifest["families"][family]["search"])
            for parameter, space in self.manifest["families"][family]["search"].items():
                if space["kind"] != "categorical":
                    require(
                        type(trial["params"][parameter]) is float,
                        "Invalid continuous search parameter",
                    )
            keys(
                trial,
                "number state params loss legs freeze data_seed error fixed_count elapsed_seconds".split(),
            )
            fields_match(
                trial,
                dict(number=i, freeze=freeze, data_seed=self.ctx.reg.data_seed),
                "numbered trial",
            )
            require(
                number(trial["elapsed_seconds"]) >= 0 and len(trial["legs"]) == 1,
                "Invalid quick trial",
            )
            leg = trial["legs"][0]
            keys(leg, ("leg", "fit", "objective", "warnings", "loss", "error"))
            fields_match(
                leg, dict(leg=0, objective=self.proofs.infos[held]), "original objective allocation"
            )
            _warnings(leg["warnings"])
            count = self.fit(
                leg["fit"],
                family,
                "inner_search",
                train,
                trial["params"],
                trial["fixed_count"],
                {"trial": i, "leg": 0},
            )
            counts.append(count)
            if leg["loss"] is None:
                require(
                    type(leg["error"]) is str and type(trial["error"]) is str,
                    "Missing numerical failure",
                )
                fields_match(trial, dict(state="FAIL", loss=None), "failed trial")
            else:
                require(
                    count["completed"] and number(leg["loss"]) >= 0 and leg["error"] is None,
                    "Invalid completed leg",
                )
                fields_match(
                    trial, dict(state="COMPLETE", loss=leg["loss"], error=None), "completed trial"
                )
                winners.append(trial)
        require(bool(winners), "No concluded winning trial")
        winner = min(winners, key=lambda t: (t["loss"], t["number"]))
        fields_match(
            history,
            dict(
                winner=winner["number"],
                fixed_count=winner["fixed_count"],
                counts=add_counts(counts),
            ),
            "original numerical winner",
        )
        same(
            origin,
            dict(
                family=family,
                parent_id=rid,
                winner=winner["number"],
                params_json=encoded(winner["params"]),
                fixed_count=winner["fixed_count"],
                max_label_as_of=max(self.proofs.infos[r]["label_as_of"] for r in (train, held)),
                allocation_ids=[self.proofs.ids[r] for r in (train, held)],
                trial_evidence_id=scope_id("study-report", history),
            ),
            "study origin",
        )

    def settings(self, family, study):
        if study is None:
            return (
                self.manifest["families"][family]["defaults"],
                self.manifest["boosting"]["default_count"] if family == "lightgbm" else None,
                dict(kind="manifest_default", max_label_as_of=None),
            )
        from ._research_proofs import legacy

        return (
            legacy(study["params_json"]),
            study["fixed_count"],
            dict(
                kind="winning_trial",
                parent=study["parent_id"],
                number=study["winner"],
                freeze=self.ctx.lineage.freeze,
                max_label_as_of=study["max_label_as_of"],
            ),
        )
