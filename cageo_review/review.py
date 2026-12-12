"""A standalone, image-free demonstration of mineral-role routing."""

import argparse
from math import isclose, log, log1p


def check(observed, expected):
    if not isclose(observed, expected, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError(f"Expected {expected}, got {observed}")


def mix(direct, mapped, g):
    return tuple(g * d + (1 - g) * m for d, m in zip(direct, mapped, strict=True))


def verify(p, scale):
    weighted = (scale * p[0], *p[1:])
    return tuple(v / sum(weighted) for v in weighted), sum(weighted)


def support_bounds(total, hits, support):
    """Feasible subgroup recall from counts, not a sampling interval."""
    if not (0 < support <= total and 0 <= hits <= total):
        raise ValueError("Invalid counts")
    return max(0, hits - total + support) / support, min(support, hits) / support


def examples():
    # Synthetic role order: target, Ti interference, gangue, metallic interference.
    direct = (0.20, 0.32, 0.25, 0.23)
    mapped = (0.60, 0.30, 0.05, 0.05)
    check(sum(direct), 1)
    check(sum(mapped), 1)
    a, b = direct[1], mapped[1]
    vd, zd = verify(direct, 0.5)
    vm, zm = verify(mapped, 0.5)
    if not a > b or not vd[1] < vm[1]:
        raise ValueError("Expected a preference reversal for role 1")
    print(f"Ti, direct vs mapped: {a:.2f} vs {b:.2f}; verified: {vd[1]:.6f} vs {vm[1]:.6f}")
    for g in (0, 0.25, 0.5, 0.75, 1):
        p = mix(direct, mapped, g)
        check(log(a / p[1]), -log1p(-(1 - g) * (a - b) / a))
        q, z = verify(p, 0.5)
        check(z, g * zd + (1 - g) * zm)
        alpha = g * zd / z
        for x, y in zip(q, mix(vd, vm, alpha), strict=True):
            check(x, y)

    # Use a different scale to avoid a tie at the mapped endpoint.
    for scale, expected in ((1.0, 5 / 7), (0.75, 15 / 32)):
        md = scale * direct[0] - direct[1]
        mm = scale * mapped[0] - mapped[1]
        crossing = mm / (mm - md)
        check(crossing, expected)
        q, _ = verify(mix(direct, mapped, crossing), scale)
        check(q[0], q[1])
        if not min(q[:2]) > max(q[2:]):
            raise ValueError("The crossing is not a tie for first place")
        print(f"Target scale {scale:.2f}: tie at g = {crossing:.6f}")

    # An invented group of ten records and a subgroup of two.
    for hits, bounds in ((7, (0, 1)), (9, (0.5, 1))):
        for got, expected in zip(support_bounds(10, hits, 2), bounds, strict=True):
            check(got, expected)
    print("Synthetic identities, crossings and subgroup bounds: OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only", action="store_true",
                        help="Explicitly select the only available mode (also the default).")
    parser.parse_args()
    examples()
