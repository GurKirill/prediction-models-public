"""Baseline and scorecard state reconstruction in the trusted contract's feature order."""

from dataclasses import asdict
from math import ceil
import numpy as np
from scipy.special import logit

from ._artifact_json import integer, keys, near, number, require, same
from .preprocessing import VenueReference
from .scorecard import FACTOR, round_point


def venue(state, contract, rows):
    keys(state, ("group", "measures"))
    same(state["group"], contract.venue_group, "venue group")
    keys(state["measures"], contract.venue_measures)
    measures = {}
    for name in contract.venue_measures:
        ref = state["measures"][name]
        keys(ref, ("pooled", "groups", "derived"))
        same(ref["derived"], "venue_z__" + name, "derived name")
        pooled, groups = ref["pooled"], ref["groups"]
        require(type(groups) is dict, "Invalid venue groups")
        for v in [pooled, *groups.values()]:
            keys(v, ("n", "mean", "scale"))
            require(integer(v["n"]) <= rows and number(v["scale"]) > 0, "Invalid venue statistics")
            number(v["mean"])
        if pooled["n"] == 0:
            near(pooled["mean"], 0)
            near(pooled["scale"], 1)
        require(sum(v["n"] for v in groups.values()) <= pooled["n"], "Invalid venue support")
        for v in groups.values():
            if v["n"] < 20:
                same([v["mean"], v["scale"]], [pooled["mean"], pooled["scale"]], "pooled fallback")
        measures[name] = ref
    return VenueReference(contract.venue_group, measures)


def _feature(f, contract, rows, pos, minimum, eligible):
    keys(f, ("name categorical ranks unseen_rank cuts bins increasing iv coefficient").split())
    name, iv = eligible
    same(
        [f["name"], f["iv"], f["categorical"]],
        [name, iv, name in contract.categorical],
        "scorecard selected feature",
    )
    ranks, unseen = f["ranks"], f["unseen_rank"]
    require(type(ranks) is dict and type(f["increasing"]) is bool, "Invalid card order")
    if f["categorical"]:
        levels = set(map(integer, ranks.values()))
        require(
            levels
            and levels == set(range(len(levels)))
            and (unseen is None or integer(unseen) in levels),
            "Invalid category ranks",
        )
    else:
        same([ranks, unseen], [{}, None], "numeric ranks")
    cuts, bins = f["cuts"], f["bins"]
    require(
        type(cuts) is list
        and len(cuts) <= 2
        and len(bins) == len(cuts) + 2
        and all(number(b) > number(a) for a, b in zip(cuts, cuts[1:])),
        "Invalid card cuts",
    )
    for cut in cuts:
        number(cut)
    if f["categorical"]:
        # Every ordinary bin is required below to have observed support. Use the scorer's
        # float32 rank representation and left-sided assignment, including cut equality.
        ordinary = np.searchsorted(cuts, np.asarray(list(levels), dtype=np.float32), side="left")
        require(set(ordinary) == set(range(len(cuts) + 1)), "Unreachable categorical scorecard bin")
    coef = number(f["coefficient"])
    counts = positives = 0
    actual_iv = 0.0
    woes = []
    for i, b in enumerate(bins):
        keys(b, "kind count positive woe fraction exact_points integer_points".split())
        missing = i == len(bins) - 1
        same(b["kind"], "missing" if missing else "ordinary", "card bin kind")
        n = integer(b["count"], 0 if missing else minimum)
        k = integer(b["positive"])
        require(k <= n, "Invalid card bin support")
        dp = (k + 0.5) / (pos + 0.5 * len(bins))
        dn = (n - k + 0.5) / (rows - pos + 0.5 * len(bins))
        woe = np.log(dp / dn)
        near(b["woe"], woe)
        near(b["fraction"], n / rows)
        near(b["exact_points"], FACTOR * coef * woe)
        same(b["integer_points"], round_point(b["exact_points"]), "card integer contribution")
        actual_iv += (dp - dn) * woe
        counts += n
        positives += k
        if not missing:
            woes.append(woe)
    require(
        counts == rows
        and positives == pos
        and all(
            a <= b + 1e-14 if f["increasing"] else b <= a + 1e-14 for a, b in zip(woes, woes[1:])
        ),
        "Invalid card counts or monotonicity",
    )
    near(iv, actual_iv)


def custom_state(spec, custom, contract, audit):
    family = spec.family
    rows = audit["optimizer"]["rows"]
    prior = audit["treatment"]["natural_prior"]
    if family == "prevalence":
        same(custom, {"probability": prior}, "class prevalence")
    elif family in ("recency", "checklist"):
        same(
            custom,
            dict(
                feature=contract.baseline[family],
                censoring=(
                    "feature builder substitutes elapsed time since signup"
                    if family == "recency"
                    else None
                ),
            ),
            "rank feature and censoring",
        )
    elif family == "rule":
        keys(custom, ("terms",))
        rules = [
            ("recency", 0.75, "ge"),
            ("activity_change", 0.25, "le"),
            ("breadth", 0.25, "le"),
            ("past_payment_trouble", 0.75, "gt"),
        ]
        for (role, quantile, op), term in zip(rules, custom["terms"], strict=True):
            threshold = term["threshold"]
            if threshold is not None:
                number(threshold)
            same(
                term,
                dict(
                    name=contract.baseline[role],
                    quantile=quantile,
                    operator=op,
                    threshold=threshold,
                ),
                "rule term",
            )
    elif family == "scorecard":
        keys(
            custom,
            (
                "venue_reference features intercept reference_log_odds reference_odds exact_base "
                "integer_base min_ordinary_support optimizer_rows smoothing C eligible_iv "
                "training_rounding_error"
            ).split(),
        )
        reference = venue(custom["venue_reference"], contract, rows)
        custom["venue_reference"] = asdict(reference)
        floor_count = ceil(0.05 * rows)
        same(
            [custom[k] for k in ("min_ordinary_support", "optimizer_rows", "smoothing", "C")],
            [floor_count, rows, 0.5, audit["parameters"]["C"]],
            "card support and parameters",
        )
        near(custom["reference_log_odds"], logit(prior))
        near(custom["reference_odds"], np.exp(custom["reference_log_odds"]))
        intercept = number(custom["intercept"])
        near(custom["exact_base"], 50 + FACTOR * (intercept - custom["reference_log_odds"]))
        same(custom["integer_base"], round_point(custom["exact_base"]), "card base integer")
        valid = {*contract.columns, *(r["derived"] for r in reference.measures.values())}
        ivs = custom["eligible_iv"]
        require(
            type(ivs) is list
            and all(
                type(p) is list and len(p) == 2 and p[0] in valid and number(p[1]) > 0 for p in ivs
            )
            and len({p[0] for p in ivs}) == len(ivs)
            and sorted(ivs, key=lambda p: (-p[1], p[0])) == ivs,
            "Invalid eligible IV ranking",
        )
        selected = custom["features"]
        require(type(selected) is list and len(selected) == min(len(ivs), 6), "Invalid shortlist")
        for f, entry in zip(selected, ivs[:6], strict=True):
            _feature(f, contract, rows, audit["optimizer"]["class_counts"][1], floor_count, entry)
        if not selected:
            near(intercept, custom["reference_log_odds"])
        error = custom["training_rounding_error"]
        keys(error, ("mean_absolute", "maximum_absolute"))
        require(
            0 <= number(error["mean_absolute"]) <= number(error["maximum_absolute"]) <= 1,
            "Invalid rounding error summary",
        )
    else:
        keys(custom, ())
    return custom
