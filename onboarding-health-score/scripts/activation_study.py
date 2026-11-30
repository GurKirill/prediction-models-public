#!/usr/bin/env python3
"""Manage a registered SaaS study with its frozen inputs and evaluation store."""

import argparse
import json

from activation.study import cached_result, final_only, prepare, provision_once
from activation.study_data import generate_public

if __name__ == "__main__":
    actions = {
        "generate": generate_public,
        "provision": provision_once,
        "prepare": prepare,
        "final-only": final_only,
        "cache": cached_result,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    action = parser.parse_args().action
    try:
        print(json.dumps(actions[action](), indent=2))
    except FileNotFoundError as exc:
        parser.error(str(exc))
