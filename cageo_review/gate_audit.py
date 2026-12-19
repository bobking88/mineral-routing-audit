"""Audit fixed two-branch predictions. Python 3.10+, standard library only."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from fractions import Fraction
from math import exp
from pathlib import Path

ROLES = ("T", "Ti", "G", "Met")  # earlier index wins a tie
COLUMNS = tuple(f"{branch}_{role}" for branch in "dm" for role in ROLES)


def winner(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def interval(mapped, direct, index):
    """Return (lower, upper, lower_closed, upper_closed) or None.

    Inputs are unnormalised verified scores at g=0 and g=1. Use rational
    arithmetic for breakpoints so that singleton intervals respect priority.
    """
    if not 0 <= index < len(mapped) or len(mapped) != len(direct):
        raise ValueError("invalid endpoint dimensions or class")
    left, right = Fraction(0), Fraction(1)
    lc = rc = True
    for k in range(len(mapped)):
        if index == k:
            continue
        a = Fraction(mapped[index]) - Fraction(mapped[k])
        b = Fraction(direct[index]) - Fraction(direct[k]) - a
        closed = index < k
        if not b:
            if a < 0 or (a == 0 and not closed):
                return None
            continue
        cut = -a / b
        if b > 0:
            if cut > left:
                left, lc = cut, closed
            elif cut == left:
                lc = lc and closed
        else:
            if cut < right:
                right, rc = cut, closed
            elif cut == right:
                rc = rc and closed
        if left > right or (left == right and not (lc and rc)):
            return None
    return left, right, lc, rc


def prob(value):
    x = Fraction(str(value))
    if not 0 <= x <= 1:
        raise ValueError("expected probability in [0,1]")
    return x


def endpoints(row):
    """Fixed target multiplier; use supplied probabilities without rescaling."""
    eta = float(row["eta"])
    if not 0 <= eta <= 2:
        raise ValueError("expected total penalty in [0,2] for two unit verifiers")
    scale = Fraction.from_float(exp(-eta))
    data = []
    for z in ("m", "d"):
        scores = tuple(prob(row[f"{z}_{k}"]) for k in ROLES)
        if abs(sum(scores) - 1) > Fraction(1, 100000):
            raise ValueError("branch vector must sum to 1 within 1e-5")
        data.append((scores[0] * scale, *scores[1:]))
    return tuple(data)


def audit_row(row):
    y, p = (ROLES.index(row[key]) for key in ("true", "pred"))
    result = Counter(rows=1, hits=int(y == p), errors=int(y != p),
                     membership_hits=int((y == 0) == (p == 0)),
                     selected=int(p == 0), true_selected=int(p == y == 0))
    if "reference" in row:
        h = ROLES.index(row["reference"])
        result.update(corrected=int(h != y == p), introduced=int(h == y != p),
                      switched_wrong=int(h != p and y not in (h, p)),
                      entered=int(h != 0 == p), removed=int(h == 0 != p),
                      membership_change=int((p == 0) == (y == 0)) -
                                        int((h == 0) == (y == 0)))
    if any(key in row for key in (*COLUMNS, "eta", "gate")):
        m, d = endpoints(row)
        g = prob(row["gate"])
        if winner([(1-g)*a + g*b for a, b in zip(m, d)]) != p:
            raise ValueError("stored decision inconsistent with archived precision")
        possible = {j for j in range(4) if interval(m, d, j) is not None}
        if p not in possible:
            raise ArithmeticError("observed decision is not feasible")
        result.update(full_rows=1, impossible=int(y not in possible),
                      recoverable=int(p != y and y in possible),
                      oracle_hits=int(y in possible),
                      membership_oracle_hits=int(any((j == 0) == (y == 0)
                                                     for j in possible)))
    else:
        m, d = (ROLES.index(row[key]) for key in ("mapped", "direct"))
        v = min(prob(row["v_Ti"]), prob(row["v_Met"]))
        # A recorded tie at 0.50 is not enough to certify a neutral penalty.
        common = m == d and (m != 0 or v > Fraction(1, 2))
        if common and m != p:
            raise ValueError("inconsistent common-winner record")
        result.update(partial_rows=1, certified_errors=int(p != y and common),
                      unresolved_errors=int(p != y and not common))
    return result


def audit(rows):
    total = Counter()
    signature = None
    for row in rows:
        keys = frozenset(row)
        if signature is None:
            signature = keys
        if keys != signature or None in keys:
            raise ValueError("supply one complete schema per file")
        total.update(audit_row(row))
    if not total["rows"]:
        raise ValueError("empty file")
    return dict(sorted(total.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            parser.error("missing or repeated header")
        print(json.dumps(audit(reader), indent=2))


if __name__ == "__main__":
    main()
