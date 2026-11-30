"""Canonical finite JSON with explicit scalar-string and structural checks."""

from datetime import datetime, timedelta
import json
import math
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(value, expected):
    require(type(value) is dict and value.keys() == set(expected), "Unexpected artifact fields")


def _scalars(value):
    if isinstance(value, str):
        value.encode("utf8", errors="strict")
    elif type(value) is dict:
        for k, v in value.items():
            require(isinstance(k, str), "Expected string object keys")
            _scalars(k)
            _scalars(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _scalars(item)


def encode(value) -> bytes:
    _scalars(value)
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf8")


def unique_fields(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "Duplicate JSON key")
    return value


def decode(data: bytes):
    value = json.loads(data.decode("utf8"), object_pairs_hook=unique_fields)
    require(encode(value) == data, "Noncanonical artifact JSON")
    return value


def same(value, expected, label):
    require(encode(value) == encode(expected), f"Inconsistent {label}")


def integer(value, minimum=0):
    require(type(value) is int and value >= minimum, "Expected bounded integer")
    return value


def number(value):
    require(type(value) in (float, int) and math.isfinite(value), "Expected finite real number")
    return value


def near(value, expected):
    require(
        math.isclose(number(value), expected, abs_tol=1e-14, rel_tol=1e-14),
        "Inconsistent fitted numeric state",
    )


def sha(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "Invalid SHA256")
    return value


def clock(value):
    require(isinstance(value, str), "Expected historical timestamp")
    stamp = datetime.fromisoformat(value)
    require(
        stamp.utcoffset() == timedelta(0) and stamp.isoformat() == value,
        "Expected canonical UTC timestamp",
    )
    return stamp
