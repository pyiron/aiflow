"""Fixture: a from-scratch solution that passes all five tiers."""

import math


def _energy(x: float) -> float:
    return math.cos(x) + 0.5 * x**2


def main() -> dict:
    xs = [i / 100.0 for i in range(-200, 201)]
    lowest = min(xs, key=_energy)
    return {"barrier_eV": round(_energy(2.0) - _energy(lowest), 6)}


if __name__ == "__main__":
    print(main())
