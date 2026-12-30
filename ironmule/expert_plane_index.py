"""Reconcile a sparse expert cache with its authoritative, complete plane bank.

Coverage comes from routing evidence, never from file size, zeros, hashes or
recent performance. A skipped position is a hole even if its bytes are zero.
"""

import re
from collections import Counter

from ._experience_store import encode, sha
from .expert_sector_layout import PLANE

ZERO = sha(bytes(PLANE))
EXPERTS = 256


def _check(rule):
    if not rule:
        raise ValueError("unverified sparse plane projection")


def _hashes(pair):
    return (
        type(pair) is tuple
        and len(pair) == 2
        and all(type(d) is str and re.fullmatch(r"[a-f0-9]{64}", d) for d in pair)
    )


def touched(records):
    _check(type(records) is tuple and records)
    for row in records:
        _check(
            type(row) is tuple
            and len(row) == EXPERTS
            and all(type(n) is int and 0 <= n <= 256 for n in row)
        )
        total = sum(row)
        _check(16 <= total <= 2048 and total % 8 == 0 and max(row) <= total // 8)
    return frozenset(i for row in records for i, x in enumerate(row) if x)


def audit(dense, cache, receipts, primary, second):
    left, right = touched(primary), touched(second)
    _check(type(receipts) is dict and set(receipts) == {str(i) for i in right})
    _check(type(dense) is type(cache) is tuple and len(dense) == len(cache) == EXPERTS)
    counts = Counter()
    for i, (real, saved) in enumerate(zip(dense, cache, strict=True)):
        _check(_hashes(real) and _hashes(saved))
        if i in left:
            _check(saved == real)
        else:
            _check(saved == (ZERO, ZERO))
        if i in right:
            reported = receipts[str(i)]
            _check(type(reported) is list and list(real) == reported)
        label = (
            "both"
            if i in left and i in right
            else "primary"
            if i in left
            else "secondary"
            if i in right
            else "unused"
        )
        counts[label] += 1
    return {
        "population": EXPERTS,
        "original": sha(encode(dense)),
        "cache": sha(encode(cache)),
        "secondary": sha(encode(receipts)),
        "common": sorted(left & right),
        "counts": dict(counts),
    }


def match(report, target):
    """Match diagnostic shapes only. Never change an inference assignment."""
    _check(type(target) is int and 0 <= target < EXPERTS)
    choices = report.get("common") if type(report) is dict else None
    _check(
        type(choices) is list
        and all(type(i) is int and 0 <= i < EXPERTS for i in choices)
        and sorted(set(choices)) == choices
    )
    retained = [i for i in choices if i % 2 == target % 2]
    _check(retained)
    return min(retained, key=lambda i: (abs(i - target), i))
