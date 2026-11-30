"""Daily vectorized transition kernel shared by warehouse generation and counterfactuals."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binom

from .random import draw_matrix

INACTIVE, ACTIVE, OFF, RETRY, LAPSED = range(5)
EVENTS = (
    "class_scheduled",
    "booking_received",
    "booking_cancelled",
    "attendance_recorded",
    "no_show_marked",
    "pass_sold",
    "message_sent",
    "report_viewed",
    "integration_synced",
)
AREAS = (
    "timetable",
    "bookings",
    "bookings",
    "attendance",
    "attendance",
    "passes",
    "messaging",
    "reports",
    "integrations",
)
SUBS = (
    "started",
    "autorenew_off",
    "autorenew_on",
    "plan_changed",
    "renewed",
    "payment_failed",
    "payment_recovered",
    "lapsed",
    "reactivated",
)
STEPS = ("studio_configured", "first_timetable", "first_booking", "first_attendance")
USERS = ("created", "role_changed", "deactivated", "reactivated")
ROLES = ("owner", "manager", "instructor", "front_desk")
# Positional streams are part of v1. Appending columns preserves existing streams.
STATIC = (
    "signup",
    "fit",
    "setup",
    "price",
    "fragility",
    "clients",
    "venue",
    "discipline",
    "region",
    "channel",
    "team",
    "size_missing",
    "internal",
    "tracking",
    "skew",
    "plan",
    "helper_role",
    "extra_staff",
    "initial_champion",
    "entry_area",
    "area_capacity",
)
DAILY = (
    "engagement_a",
    "engagement_b",
    "shock_start",
    "shock_size",
    "champion_exit",
    "champion_return",
    "join",
    "leave",
    "role",
    "role_value",
    "week",
    "class",
    "class_size",
    "platform",
    "user",
    "booking",
    "cancel",
    "attendance",
    "no_show",
    "pass",
    "message",
    "report",
    "integration",
    "setup_step",
    "closure",
    "closure_mode",
    "winddown",
    "cancel_intent",
    "reverse",
    "cycle_noise",
    "failure",
    "recover",
    "reactivate",
    "change_plan",
    "sub_lag",
    "member_lag",
    "step_lag",
    "dup",
    "split",
    "a0",
    "a1",
    "a2",
    "a3",
    "a4",
    "a5",
    "a6",
    "a7",
    "a8",
    "learn_area",
    "area_choice",
)


AREA_BITS = np.left_shift(1, np.arange(7))
EVENT_AREA_BITS = AREA_BITS[[0, 1, 1, 2, 2, 3, 4, 5, 6]]
AREA_COUNT = np.array([i.bit_count() for i in range(128)])


def _category(draw, weights):
    cumulative = np.cumsum(weights, dtype=float)
    return np.searchsorted(cumulative, draw * cumulative[-1], side="right").clip(
        0, len(cumulative) - 1
    )


def logistic(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


class Calendar:
    def __init__(self, config):
        self.params = p = config.simulation
        self.days = (config.history_end - config.history_start).days
        dates = pd.date_range(config.history_start, periods=self.days + 400)
        self.dom = dates.day.to_numpy()
        self.last_dom = dates.days_in_month.to_numpy()
        self.month = dates.month.to_numpy()
        self.weekday = dates.dayofweek.to_numpy()
        angle = 2 * np.pi * (dates.dayofyear.to_numpy() / 365.2425 - p["season_phase"])
        self.wave = (
            np.sin(angle)
            if config.world == "A"
            else (1 - p["season_second_harmonic"]) * np.sin(angle)
            + p["season_second_harmonic"] * np.cos(2 * angle)
        )
        self.season = 1 + p["season_amplitude"] * self.wave
        weights = 1 + p["signup_season_amplitude"] * self.wave[: self.days]
        self.signup_cdf = np.cumsum(weights) / weights.sum()
        self.launch, self.price, self.competition = [
            int(p[key] * self.days)
            for key in (
                "feature_launch_fraction",
                "price_shift_fraction",
                "competition_shift_fraction",
            )
        ]
        self.incident = np.zeros(len(dates), dtype=bool)
        for start in range(p["incident_start_day"], self.days, p["incident_interval"]):
            self.incident[start : start + p["incident_duration"]] = True


def initialize(config, cal, ids):
    p = config.simulation
    u = dict(zip(STATIC, draw_matrix(config, ids, 0, 0, "static-v1", len(STATIC)), strict=True))
    signup = np.searchsorted(cal.signup_cdf, u["signup"]).clip(0, cal.days - 1)
    # The first few IDs are reserved defect witnesses in every population prefix.
    signup = np.where(ids < 5, np.minimum(ids + 1, cal.days - 1), signup)
    channel = (u["channel"] * 3).astype(int)
    missing = u["size_missing"] < np.where(
        channel == 2,
        config.simulation["size_missing_partner"],
        config.simulation["size_missing_other"],
    )
    first_area = _category(u["entry_area"], p["initial_area_weights"])
    first_area = np.where(ids == 0, 0, first_area)  # Reserved public timetable witness.
    capacity = 1 + _category(u["area_capacity"], p["adoption_capacity_weights"])
    z = np.zeros(len(ids), dtype=int)
    return dict(
        id=ids,
        signup=signup,
        fit=u["fit"],
        setup=u["setup"],
        price=u["price"],
        fragility=u["fragility"],
        clients=u["clients"],
        venue=(u["venue"] * 3).astype(int),
        discipline=(u["discipline"] * 4).astype(int),
        region=(u["region"] * 4).astype(int),
        channel=channel,
        team=(p["team_min"] + u["team"] * p["team_width"]).astype(int),
        missing=missing | (ids == 0),
        internal=(u["internal"] < config.simulation["internal_fraction"]) | (ids == 1),
        tracking=(u["tracking"] >= config.simulation["mobile_optout"]) & (ids != 2),
        skew=(u["skew"] < config.simulation["clock_skew_probability"]) | (ids == 3),
        plan=(u["plan"] * 3).astype(int),
        extra=u["extra_staff"] < p["third_member_probability"],
        staff_role=1 + (u["helper_role"] * 3).astype(int),
        engagement=(u["fit"] - 0.5) * p["initial_fit_scale"],
        prior=(u["fit"] - 0.5) * p["initial_fit_scale"],
        adoption_drive=p["initial_breadth"] + p["initial_setup_effect"] * u["setup"],
        adopted_areas=AREA_BITS[first_area],
        area_capacity=capacity,
        off_cause=z.copy(),
        retry_cause=z.copy(),
        cycle_shock=np.full(len(ids), 0.5, dtype=float),
        shock=z.copy().astype(float),
        champion=np.ones(len(ids), bool),
        owner_member=np.ones(len(ids), bool),
        employee=z.copy(),
        week_open=np.ones(len(ids), bool),
        closure=z.copy(),
        state=z.copy(),
        anchor=signup.copy(),
        deadline=z.copy() - 1,
        steps=z.copy(),
        last_sub=z.copy() - 1,
        last_member0=z.copy() - 1,
        last_member1=z.copy() - 1,
        last_member2=z.copy() - 1,
        last_step=z.copy() - 1,
        lifetime=z.copy(),
        last_activity=z.copy() - 1,
    )


def lag(draw, p):
    # The long tail has bounded support, enabling finite exact pending queues.
    tail = p["long_lag_probability"]
    return np.where(
        draw < tail,
        p["long_lag_min"]
        + np.floor(draw / max(tail, 1e-12) * (p["long_lag_max_days"] - p["long_lag_min"] + 1)),
        np.where(
            draw < p["two_day_lag_quantile"], 2, np.where(draw < p["one_day_lag_quantile"], 1, 0)
        ),
    ).astype(int)


@dataclass
class Day:
    counts: list
    arrival: list
    mobile: np.ndarray
    user: np.ndarray
    subs: list
    members: list
    steps: list
    true_core: np.ndarray
    duplicate: np.ndarray
    split: np.ndarray
    lapse_cause: np.ndarray


def advance(s, day, rollout, cfg, cal):
    p = cfg.simulation
    ids = s["id"]
    day = np.broadcast_to(np.asarray(day), ids.shape)
    u = dict(zip(DAILY, draw_matrix(cfg, ids, day, rollout, "daily-v1", len(DAILY)), strict=True))
    age = day - s["signup"]
    start = age == 0
    alive = age >= 0
    paid = alive & (start | np.isin(s["state"], [ACTIVE, OFF, RETRY]))
    trading = paid & (s["closure"] != 2)
    innovation = (u["engagement_a"] + u["engagement_b"] - 1) * p["triangular_noise_scale"]
    s["shock"] = s["shock"] * p["shock_persistence"] + (
        (u["shock_start"] < p["shock_probability"])
        * (u["shock_size"] - p["shock_center"])
        * p["shock_size_scale"]
    )
    mean = (
        p["engagement_fit"] * (s["fit"] - 0.5)
        + p["engagement_setup"] * (s["setup"] - 0.5)
        + p["engagement_champion"] * (s["champion"] - 0.5)
    )
    mean += (
        s["shock"]
        - p["winddown_drag"] * (s["closure"] > 0)
        - p["competition_drag"] * (day >= cal.competition)
    )
    rho = p["engagement_persistence"]
    s["engagement"] = np.where(
        alive,
        rho * s["engagement"] + (1 - rho) * mean + p["engagement_innovation"] * innovation,
        s["engagement"],
    )
    s["prior"] = (1 - p["trend_rate"]) * s["prior"] + p["trend_rate"] * s["engagement"]
    s["adoption_drive"] += np.where(
        trading,
        p["adoption_speed"]
        * (logistic(s["engagement"] + s["setup"] - p["adoption_center"]) - s["adoption_drive"]),
        0.0,
    )
    current_count = AREA_COUNT[s["adopted_areas"]]
    learn = (
        trading
        & (current_count < s["area_capacity"])
        & (u["learn_area"] < p["new_area_daily"] * s["adoption_drive"])
    )
    if learn.any():
        free = (s["adopted_areas"][learn, None] & AREA_BITS) == 0
        free[:, -1] &= day[learn] >= cal.launch
        choices = np.cumsum(free * np.asarray(p["new_area_weights"]), axis=1)
        available = choices[:, -1]
        selected = (
            (choices <= u["area_choice"][learn, None] * available[:, None]).sum(axis=1).clip(0, 6)
        )
        s["adopted_areas"][learn] |= np.where(available > 0, AREA_BITS[selected], 0)
    adopted_count = AREA_COUNT[s["adopted_areas"]]
    breadth = adopted_count / len(AREA_BITS)
    members = []

    def member(mask, slot, kind, role):
        key = f"last_member{slot}"
        arrival = np.maximum(day + lag(u["member_lag"], p), s[key])
        arrival = np.where(start, day, arrival)
        s[key] = np.where(mask, arrival, s[key])
        members.append((mask, slot, kind, role, arrival))

    member(start, 0, "created", 0)
    member(start & s["extra"], 2, "created", 2)
    lost = trading & (age > 0) & s["champion"] & (u["champion_exit"] < p["champion_loss"])
    returned = trading & ~s["champion"] & (u["champion_return"] < p["champion_return"])
    departed = lost & (u["role_value"] < p["champion_departure_observed"])
    member(departed, 0, "deactivated", -1)
    member(returned & ~s["owner_member"], 0, "reactivated", 0)
    s["owner_member"] = (s["owner_member"] & ~departed) | returned
    s["champion"] = (s["champion"] & ~lost) | returned
    joins = (
        trading
        & (s["employee"] != 1)
        & (u["join"] < p["employee_join"] * (p["employee_join_floor"] + s["setup"]))
    )
    leaves = trading & (s["employee"] == 1) & (u["leave"] < p["employee_leave"])
    changes = trading & (s["employee"] == 1) & ~leaves & (u["role"] < p["role_change"])
    new_role = 1 + (s["staff_role"] % 3)
    member(joins & (s["employee"] == 0), 1, "created", s["staff_role"])
    member(joins & (s["employee"] == 2), 1, "reactivated", s["staff_role"])
    member(leaves, 1, "deactivated", -1)
    member(changes, 1, "role_changed", new_role)
    s["staff_role"] = np.where(changes, new_role, s["staff_role"])
    s["employee"] = np.where(joins, 1, np.where(leaves, 2, s["employee"]))
    e = s["engagement"]
    s["week_open"] = np.where(
        alive & (age % 7 == 0),
        u["week"]
        < logistic(
            p["week_intercept"]
            + p["week_engagement"] * e
            + p["operating_season_effect"] * cal.wave[day]
        ),
        s["week_open"],
    )
    staff = s["champion"].astype(int) + (s["employee"] == 1) + s["extra"]
    operating = trading & s["week_open"] & (staff > 0)
    chance = (
        logistic(
            p["class_intercept"]
            + p["class_engagement"] * e
            + p["class_adoption"] * breadth
            + p["class_staff_effect"] * (staff - 1)
        )
        * cal.season[day]
        * np.where(cal.weekday[day] < 5, p["weekday_activity"], p["weekend_activity"])
    )
    held = operating & (u["class"] < chance)
    size = 1 + np.floor(
        -np.log(np.maximum(1 - u["class_size"], 1e-12)) * (p["class_size_floor"] + breadth)
    ).astype(int)
    classes = held * size
    bookings = classes * (1 + np.floor(p["bookings_per_class_width"] * u["booking"]).astype(int))
    cancels = np.floor(
        bookings * u["cancel"] ** (p["cancel_exponent"] + p["cancel_client_loading"] * s["clients"])
    ).astype(int)
    recording = logistic(
        p["record_intercept"] + p["record_engagement"] * e + p["record_setup"] * s["setup"]
    )
    attendance = (classes == 1) & (u["attendance"] < recording)
    attendance = attendance.astype(int)
    multiple = classes > 1
    if multiple.any():
        # One keyed quantile samples the exact sum of independent Bernoulli class records.
        attendance[multiple] = binom.ppf(
            1 - u["attendance"][multiple], classes[multiple], recording[multiple]
        ).astype(int)
    no_shows = np.floor(
        (attendance + 1)
        * u["no_show"] ** (p["no_show_exponent"] + p["no_show_client_loading"] * s["clients"])
    ).astype(int)
    counts = [
        classes,
        bookings,
        cancels,
        attendance,
        no_shows,
        operating * (u["pass"] < p["pass_rate"] * breadth) * size,
        operating * (u["message"] < p["message_rate"] * breadth),
        operating * (u["report"] < p["report_rate"] * breadth),
        operating * (day >= cal.launch) * (u["integration"] < p["integration_rate"] * breadth),
    ]
    counts = [
        count * ((s["adopted_areas"] & bit) != 0)
        for count, bit in zip(counts, EVENT_AREA_BITS, strict=True)
    ]
    attendance = counts[3]
    mobile = u["platform"] < p["mobile_fraction"]
    observed = ~mobile | (s["tracking"] & ~cal.incident[day])
    counts = [np.asarray(x * observed, dtype=int) for x in counts]
    user = np.where(
        (s["employee"] == 1) & ((u["user"] < p["employee_activity_share"]) | ~s["champion"]),
        1,
        np.where(
            s["extra"] & ((u["user"] < p["third_member_activity_share"]) | ~s["champion"]), 2, 0
        ),
    )
    arrivals = [day + lag(u[f"a{i}"], p) for i in range(len(EVENTS))]
    total = np.sum(counts, axis=0)
    s["lifetime"] += total
    s["last_activity"] = np.where(total > 0, day, s["last_activity"])
    steps = []
    for i, gate in enumerate(
        [
            trading
            & (u["setup_step"] < p["setup_step_floor"] + p["setup_step_effect"] * s["setup"]),
            counts[0] > 0,
            counts[1] > 0,
            counts[3] > 0,
        ]
    ):
        mask = gate & (s["steps"] == i)
        arrival = np.maximum(day + lag(u["step_lag"], p), s["last_step"])
        if i:
            arrival = np.maximum(arrival, arrivals[(0, 1, 3)[i - 1]])
        s["steps"] += mask
        s["last_step"] = np.where(mask, arrival, s["last_step"])
        steps.append((mask, i, arrival))
    subs = []

    def sub(mask, kind, reason=0):
        arrival = np.maximum(day + lag(u["sub_lag"], p), s["last_sub"])
        if kind == "started":
            arrival = day
        s["last_sub"] = np.where(mask, arrival, s["last_sub"])
        subs.append((mask, kind, reason, arrival, s["plan"].copy()))

    sub(start, "started")
    s["state"] = np.where(start, ACTIVE, s["state"])
    old = s["state"].copy()
    close = (
        paid
        & (s["closure"] == 0)
        & (u["closure"] < p["closure_daily"] * (p["closure_fragility_floor"] + s["fragility"]))
    )
    finish = (s["closure"] == 1) & (u["winddown"] < p["winddown_finish"])
    s["closure"] = np.where(
        close,
        np.where(u["closure_mode"] < p["abrupt_probability"], 2, 1),
        np.where(finish, 2, s["closure"]),
    )
    decline = np.maximum(0, s["prior"] - e)
    bill = (day > s["anchor"]) & (
        cal.dom[day] == np.minimum(cal.dom[s["anchor"]], cal.last_dom[day])
    )
    # Exclude a clamped earlier anniversary within the same month as the anchor.
    bill &= day - s["anchor"] >= 27
    new_cycle = start | (bill & paid)
    s["cycle_shock"] = np.where(new_cycle, u["cycle_noise"], s["cycle_shock"])
    difficult = (
        p["cancellation_intercept"]
        + p["poor_fit"] * (p["cancel_fit_center"] - s["fit"] - p["cancel_engagement"] * e)
        + p["price_effect"]
        * s["price"]
        * (1 + p["tier_loading"] * s["plan"] + p["price_increase_loading"] * (day >= cal.price))
        + p["decline_effect"] * decline
        + p["staff_breadth_effect"] * (staff <= 1) * (1 - breadth)
        + p["client_effect"] * (p["client_center"] - s["clients"])
        + p["narrow_maturity_effect"] * (age > p["mature_age_days"]) * (adopted_count == 1)
        + p["cycle_noise_scale"] * (s["cycle_shock"] - 0.5)
        + p["competition_cancel_shift"] * (day >= cal.competition)
    )
    natural_intent = u["cancel_intent"] < logistic(difficult)
    closing = s["closure"] > 0
    off = (old == ACTIVE) & ~start & (closing | natural_intent)
    reversed_intent = u["reverse"] < p["reversal_daily"]
    on = (old == OFF) & ~closing & reversed_intent
    # Keep the initiating mechanism unless closure blocks a naturally drawn reversal.
    s["off_cause"] = np.where(off, (closing & ~natural_intent).astype(int), s["off_cause"])
    blocked = (old == OFF) & closing & reversed_intent & (s["off_cause"] == 0)
    s["off_cause"] = np.where(blocked, 2, s["off_cause"])
    sub(off, "autorenew_off")
    sub(on, "autorenew_on")
    s["state"] = np.where(off, OFF, np.where(on, ACTIVE, old))
    change = bill & (s["state"] == ACTIVE) & (u["change_plan"] < p["plan_change"])
    s["plan"] = np.where(change, (s["plan"] + 1) % 3, s["plan"])
    sub(change, "plan_changed")
    attempt = bill & (s["state"] == ACTIVE)
    fail = attempt & (
        u["failure"] < p["payment_failure"] * (p["payment_fragility_floor"] + s["fragility"])
    )
    sub(attempt & ~fail, "renewed")
    sub(fail, "payment_failed")
    s["deadline"] = np.where(fail, day + cfg.retry_days, s["deadline"])
    recovery_draw = u["recover"] < p["recovery_daily"]
    recover = (old == RETRY) & ~closing & recovery_draw
    s["retry_cause"] = np.where(
        fail, 0, np.where((old == RETRY) & closing & recovery_draw, 3, s["retry_cause"])
    )
    sub(recover, "payment_recovered")
    voluntary = bill & (s["state"] == OFF)
    payment = (old == RETRY) & ~recover & (day == s["deadline"])
    lapse_cause = np.where(voluntary, s["off_cause"], np.where(payment, s["retry_cause"], 0))
    sub(voluntary, "lapsed", 1)
    sub(payment, "lapsed", 2)
    restart = (old == LAPSED) & (s["closure"] == 0) & (u["reactivate"] < p["reactivation_daily"])
    s["cycle_shock"] = np.where(restart, u["cycle_noise"], s["cycle_shock"])
    sub(restart, "reactivated")
    s["state"] = np.where(
        fail,
        RETRY,
        np.where(recover | restart, ACTIVE, np.where(voluntary | payment, LAPSED, s["state"])),
    )
    s["anchor"] = np.where(restart, day, s["anchor"])
    return Day(
        counts,
        arrivals,
        mobile,
        user,
        subs,
        members,
        steps,
        attendance,
        u["dup"] < p["duplicate_probability"],
        u["split"] < p["delta_split_probability"],
        lapse_cause,
    )
