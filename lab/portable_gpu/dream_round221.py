"""Offline equality witness for the two pinned x86 Q4_K × Q8_K paths.

This tests arithmetic, never latency. All 256 channels reproduce the same
weights. Multiplicity is useful for detecting lane errors, not for estimating
the frequency of disagreements in a model.
"""

from fractions import Fraction as F
from pathlib import Path
from struct import pack

from ironmule._experience_store import sha

from . import dream_packet213_build as kernel
from .dream_match import need

SOURCE = "f09b94f8267f8879b888f6200acaed37c2ddf6638320bd84f7de330261554634"
ORDERS = ((0, 1, 2, 3), (2, 3, 1, 0))


def source():
    new = Path(__file__).with_suffix(".cpp").read_bytes()
    old = kernel.plan.source()
    need(sha(new) == SOURCE and sha(old) == kernel.SOURCE, "different probe")
    gather = old[old.index(b"struct alignas(64) Panel") : old.index(b"struct Proof {")]
    need(new.count(gather) == 1, "foreign packing")
    return new


def f32(x):
    """Round a dyadic or rational value to nearest even. Normal range here only."""
    need(isinstance(x, (int, F)) and type(x) is not bool, "exact inputs required")
    if not x:
        return F(0)
    x = F(x)
    exp = abs(x.numerator).bit_length() - x.denominator.bit_length()
    if abs(x) < F(2) ** exp:
        exp -= 1
    need(-126 <= exp <= 127, "unsupported scale")
    unit = F(2) ** (exp - 23)
    result = round(x / unit) * unit
    need(abs(result) < 2**128, "overflow")
    return result


def oracle(which, case):
    """Compute each group in integers, then emulate a single rounding per FMA."""
    need(which in (0, 1) and case in range(4), "unknown row")
    sign = 1 if not which else -1
    scale = f32(F(-sign, 8 if case == 1 else 10))
    groups = ((-127, -3, 127, 0), (-127, -3, 127, 0), (0, -3, 0, 0), (-3, 0, 0, 0))[
        case
    ]
    # The seven inactive blocks and the minimum terms contribute zero.
    single = f32(sum(groups) * sign * scale)
    batch = F(0)
    for partial in groups:
        batch = f32(partial * sign * scale + batch)
    # Conversion is exact after rounding to the binary32 grid.
    return tuple(pack(">f", float(x)).hex() for x in (single, batch, single))


def audit(data):
    need(
        type(data) is bytes and 0 < len(data) <= 120000 and data.endswith(b"\n"),
        "truncated output",
    )
    lines = data.split(b"\n")[:-1]
    need(len(lines) == 16, "wrong coverage")
    result = []
    differences = 0
    for i, line in enumerate(lines):
        panel, slot = divmod(i, 4)
        which, swap = divmod(panel, 2)
        case = ORDERS[swap][slot]
        fields = line.decode("ascii").split(" ")
        need(
            fields[:5] == ["R", *map(str, (which, swap, slot, case))]
            and len(fields) == 5 + 3 * 256,
            "different placement",
        )
        values = oracle(which, case)
        need(fields[5:] == list(values) * 256, "unexpected bits or control")
        changed = values[0] != values[1]
        differences += 256 * changed
        result.append(
            {
                "which": which,
                "order": swap,
                "slot": slot,
                "case": case,
                "words": list(values),
                "distance": abs(int(values[0], 16) - int(values[1], 16)),
            }
        )
    return {
        "rows": result,
        "outputs": len(lines) * 256,
        "mismatches": differences,
        "bit_identical": not differences,
        "control_disagreement": 0,
        "performance_label": False,
        "answer_effect": None,
    }
