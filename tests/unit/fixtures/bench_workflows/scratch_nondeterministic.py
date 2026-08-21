"""Fixture: a from-scratch solution that answers differently every run.

The value stays inside the plausible range, so tiers 3 and 4 pass; tier 5
re-runs the file in a fresh interpreter and must catch the disagreement.
"""

import random


def main() -> dict:
    return {"barrier_eV": 0.5 + 0.1 * random.random()}
