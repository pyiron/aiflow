"""Fixture: a from-scratch solution that never defines ``main`` — tier 2 fails."""


def compute() -> dict:
    return {"barrier_eV": 0.5}


result = compute()
