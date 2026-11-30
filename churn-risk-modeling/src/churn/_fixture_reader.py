"""Read historical fixture data from the original owner."""

from dataclasses import asdict

from temporal_ml import _research_stages as stages
from temporal_ml._artifact_json import decode

from ._fixture_owner import load_owner


def render(result):
    raw = asdict(result)
    if isinstance(result, stages.FixtureGate):
        raw["checks"] = decode(result.checks)
    if isinstance(result, stages.FailureInspection):
        for name in ("detail", "partial"):
            if raw[name] is not None:
                raw[name] = decode(raw[name])
    if hasattr(result, "receipt"):
        raw["new_optimizer_started"] = result.receipt.new_optimizer_started
        raw["new_backend_started"] = result.receipt.new_backend_started
    return raw


def inspect(operation):
    actions = {
        "read-preflight": (stages._read_fixture_result, "dev-preflight"),
        "read-driver": (stages._read_fixture_result, "fixture-research-driver"),
        "inspect-preflight": (stages._inspect_failure, "dev-preflight"),
        "inspect-driver": (stages._inspect_failure, "fixture-research-driver"),
    }
    read, slot = actions[operation]
    reader = stages._readonly_fixture_owner(load_owner())
    return read(reader, slot)
