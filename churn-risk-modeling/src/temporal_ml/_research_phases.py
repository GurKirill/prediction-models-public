"""Recover a reached treatment transcript from its original allocation, fit and score records."""

from ._artifact_json import keys, number, require, same
from ._research_history import add_counts
from ._research_origins import scope_id
from ._research_proofs import fields_match


def verify_phase(hist, phase, method, family, fold, record, study):
    returned = "fit" in record
    keys(
        record,
        (
            "fold",
            "fit" if returned else "failure",
            *(("score_error",) if returned and "score_error" in record else ()),
        ),
    )
    same(record["fold"], fold, "original phase index")
    if "score_error" in record:
        require(
            type(record["score_error"]) is str
            and record["score_error"].startswith("FloatingPointError: "),
            "Unknown nonfatal held scoring failure",
        )
    e = record["fit" if returned else "failure"]
    params, count, settings = hist.settings(family, study)
    parent = hist.proofs.by_role["outer_train", fold, None]["request_id"]
    freeze = hist.ctx.lineage.freeze
    op = scope_id("treatment-operation", [family, method, phase, parent, settings, freeze])
    expected = dict(
        operation_id=op,
        phase=phase,
        freeze=freeze,
        family=family,
        method=method,
        parent=parent,
        settings_origin=settings,
    )
    fields_match(e, expected, "original treatment operation")
    ratios = [0.25, 0.5] if method in ("under", "over", "smotenc") else []
    events: list[dict] = []
    dispatches = {}

    def dispatch(role, leg):
        proof = hist.proofs.by_role[role, fold, leg]
        did = scope_id("dispatch", [op, len(events), proof["request_id"]])
        dispatches[role] = did
        events.extend(
            [
                dict(
                    event="dispatch",
                    dispatch_id=did,
                    request_id=proof["request_id"],
                    role=role,
                    leg=leg,
                ),
                dict(
                    event="physical_return",
                    dispatch_id=did,
                    physical_version=proof["physical_version"],
                    assigned_keys_id=proof["assigned_keys_id"],
                ),
                dict(
                    event="batch_accepted",
                    dispatch_id=did,
                    evaluable_version=proof["evaluable_version"],
                    evaluable_keys_id=proof["evaluable_keys_id"],
                ),
            ]
        )

    def fit_events(fit, leg):
        events.append(
            dict(
                event="fit_started",
                attempt_id=fit["attempt_id"],
                stage=fit["spec"]["stage"],
                ratio=fit["spec"]["ratio"],
                leg=leg,
            )
        )
        if fit["error"] is None:
            events.append(
                dict(event="fit_completed", attempt_id=fit["attempt_id"], identity=fit["identity"])
            )
        else:
            events.append(
                dict(event="fit_failed", attempt_id=fit["attempt_id"], error=fit["error"])
            )

    if ratios:
        dispatch("inner_train", 0)
        dispatch("objective", 0)
    parts = []
    require(len(e["ratios"]) <= len(ratios), "Too many ratio histories")
    for i, p in enumerate(e["ratios"]):
        ratio = ratios[i]
        keys(p, ("ratio", "loss", "legs", "release_eligible", "status", "counts"))
        same(p["ratio"], ratio, "ordered ratio candidate")
        require(len(p["legs"]) == 1, "Missing ratio leg")
        r = p["legs"][0]
        fit = r["fit"]
        keys(
            r,
            ("fit", "objective", "loss", "error", *(("warnings",) if fit["error"] is None else ())),
        )
        if "warnings" in r:
            require(
                type(r["warnings"]) is list and all(type(w) is str for w in r["warnings"]),
                "Invalid score warnings",
            )
        train = hist.proofs.by_role["inner_train", fold, 0]["request_id"]
        held = hist.proofs.by_role["objective", fold, 0]["request_id"]
        same(r["objective"], hist.proofs.infos[held], "ratio held allocation")
        fc = hist.fit(
            fit,
            family,
            "ratio_selection",
            train,
            params,
            count,
            {"leg": 0, "settings_origin": settings},
            method=method,
            ratio=ratio,
        )
        parts.append(fc)
        events.append(
            dict(
                event="ratio_leg_entered",
                ratio=ratio,
                leg=0,
                train_dispatch_id=dispatches["inner_train"],
                objective_dispatch_id=dispatches["objective"],
            )
        )
        fit_events(fit, 0)
        if fit["error"] is None:
            events.append(dict(event="score_started", ratio=ratio, leg=0))
            if r["loss"] is not None:
                require(number(r["loss"]) >= 0 and r["error"] is None, "Invalid ratio score")
                events.append(dict(event="score_completed", ratio=ratio, leg=0, loss=r["loss"]))
            else:
                require(type(r["error"]) is str and ": " in r["error"], "Missing score error")
                events.append(
                    dict(
                        event="score_failed", ratio=ratio, leg=0, error=r["error"].split(": ", 1)[1]
                    )
                )
        else:
            same([r["error"], r["loss"]], [fit["error"], None], "failed ratio leg")
        fields_match(
            p,
            dict(
                loss=r["loss"],
                status="incomplete" if r["loss"] is None else "complete",
                release_eligible=fit["audit"]["treatment"]["release_eligible"]
                if r["loss"] is not None
                else None,
                counts=fc,
            ),
            "reached ratio results",
        )
    prefix = False
    prefix_start = 0
    fit = None
    if e["status"] == "allocation_failed":
        require(
            not returned and not e["ratios"] and ratios and "chosen_ratio" not in e,
            "Invalid allocation failure",
        )
        prefix = True
    elif e["status"] == "incomplete":
        require(
            not returned
            and len(e["ratios"]) == len(ratios)
            and any(p["loss"] is None for p in e["ratios"])
            and "chosen_ratio" not in e,
            "Invalid incomplete ratios",
        )
    else:
        require(
            len(e["ratios"]) == len(ratios) and all(p["loss"] is not None for p in e["ratios"]),
            "Unconcluded required ratio search",
        )
        winner = min(e["ratios"], key=lambda p: (p["loss"], p["ratio"])) if ratios else None
        chosen = winner["ratio"] if winner else None
        same(e["chosen_ratio"], chosen, "original chosen ratio")
        if winner:
            events.append(
                dict(
                    event="ratio_chosen", ratio=chosen, release_eligible=winner["release_eligible"]
                )
            )
        prefix_start = len(events)
        dispatch("outer_train", None)
        fit = e.get("parent_fit") if returned else e.get("cause")
        require(returned or e["status"] == "parent_fit_failed", "Invalid reached parent")
        if fit is not None and "attempt_id" in fit:
            fc = hist.fit(
                fit,
                family,
                "outer" if study else "default",
                parent,
                params,
                count,
                {"settings_origin": settings},
                method=method,
                ratio=chosen,
            )
            same(bool(fc["completed"]), returned, "original parent outcome")
            parts.append(fc)
            fit_events(fit, None)
        else:
            require(not returned, "Returned fit missing")
            prefix = True
        if returned:
            eligible = (winner is None or winner["release_eligible"]) and fit["audit"]["treatment"][
                "release_eligible"
            ]
            fields_match(
                e,
                dict(
                    release_eligible=eligible,
                    status="no_ratio" if not ratios else "consulted" if eligible else "ineligible",
                ),
                "original ratio eligibility",
            )
    allowed_fields = (
        *expected,
        "ratios",
        "counts",
        "transcript",
        "status",
        *(("chosen_ratio",) if e["status"] not in ("allocation_failed", "incomplete") else ()),
        *(("parent_fit", "release_eligible") if returned else ("error",)),
        *(("cause",) if not returned and "cause" in e else ()),
    )
    keys(e, allowed_fields)
    if not returned:
        require(type(e["error"]) is str and e["error"], "Missing original phase error")
    if prefix:
        require(
            prefix_start <= len(e["transcript"]) <= len(events),
            "Impossible allocation failure prefix",
        )
        events = events[: len(e["transcript"])]
    same(e["transcript"], events, "original ordered phase transcript")
    total = add_counts(parts)
    same(e["counts"], dict(total, scheduled=len(ratios) + 1), "original reached physical attempts")
    return e, fit if returned else None
