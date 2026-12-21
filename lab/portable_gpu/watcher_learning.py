"""Fit stricter qualification margins and identify recent CUDA trial stagnation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

IMMUTABLE_GAIN = .01
TRAINING_WINDOW = 24
PLATEAU_WINDOW = 6
PLATEAU_MINIMUM = 3
COOLDOWN_NS = 3600 * 10**9
RECENT_NS = 48 * COOLDOWN_NS
_MEASURED = {"passed", "veto"}
_STATUSES = _MEASURED | {"invalid", "error", "revoked"}


def _history(history):
    """Validate compact same-base rows supplied by the journal reader."""
    if not isinstance(history, Sequence) or isinstance(history, (str, bytes)):
        raise TypeError("invalid watcher history")
    prior = 0
    for row in history:
        if not isinstance(row, Mapping):
            raise TypeError("invalid watcher history row")
        status, champion, stamp = (row.get(key) for key in ("status", "champion", "at_ns"))
        if (not isinstance(status, str) or status not in _STATUSES or not isinstance(champion, str)
                or not champion or type(stamp) is not int or stamp < prior or stamp <= 0):
            raise ValueError("invalid watcher history binding or order")
        if status in _MEASURED:
            shape, spread, regressed = (row.get(key) for key in ("shape", "control_spread", "performance_regression"))
            if (not isinstance(shape, (list, tuple)) or len(shape) != 2 or any(type(v) is not int for v in shape)
                    or shape[0] not in (128, 256, 512) or shape[1] not in (4, 8, 16, 32, 64, 128)
                    or type(spread) not in (int, float) or not 0 <= spread <= 1 or type(regressed) is not bool
                    or status == "passed" and regressed):
                raise ValueError("invalid measured watcher observation")
        prior = stamp
    return history


def train(history):
    """Use recent aggregate throughput dispersion and reliability to raise the floor.

    Use the nearest-rank 75th percentile of per-trial A/AA spreads. Add up to
    two percentage points as the observed adverse-outcome rate rises. Four
    prior neutral outcomes keep sparse reliability evidence from dominating.
    """
    recent = _history(history)[-TRAINING_WINDOW:]
    measured = [row for row in recent if row["status"] in _MEASURED]
    spreads = sorted(row["control_spread"] for row in measured)
    dispersion = spreads[math.ceil(.75 * len(spreads)) - 1] if spreads else None
    passes = sum(row["status"] == "passed" for row in recent)
    vetoes = sum(row["status"] == "veto" for row in recent)
    regressions = sum(row["performance_regression"] for row in measured)
    revocations = sum(row["status"] == "revoked" for row in recent)
    incomplete = len(recent) - passes - vetoes - revocations
    adverse = vetoes + revocations + incomplete
    adverse_rate = adverse / (len(recent) + 4)
    penalty = .02 * adverse_rate
    return {
        "status": "trained" if measured else "insufficient_evidence",
        "minimum_gain": max(IMMUTABLE_GAIN, dispersion or 0.) + penalty,
        "control_spread_p75": dispersion,
        "adverse_rate": adverse_rate,
        "reliability_penalty": penalty,
        "counts": {"history": len(recent), "measured": len(measured), "passed": passes,
                   "vetoes": vetoes, "regressions": regressions, "revocations": revocations,
                   "incomplete": incomplete},
    }


def plateau(history, champion, *, now_ns):
    """Return whether to pause or allow one re-probe against this champion.

    A completed success, revocation or champion change resets the streak.
    Invalid and interrupted attempts cannot establish stagnation, but a new
    attempt after a plateau starts restarts its cooldown.
    """
    rows = _history(history)
    if (not isinstance(champion, str) or not champion or type(now_ns) is not int or now_ns <= 0
            or rows and now_ns < rows[-1]["at_ns"]):
        raise ValueError("invalid plateau clock or champion")
    attempts = []
    for row in reversed(rows):
        if (now_ns - row["at_ns"] > RECENT_NS or row["champion"] != champion
                or row["status"] in ("passed", "revoked")):
            break
        attempts.append(row)
    vetoes = [row for row in attempts if row["status"] == "veto"][:PLATEAU_WINDOW]
    distinct = len({(tuple(row["shape"]), row.get("strategy")) for row in vetoes})
    retry = attempts[0]["at_ns"] + COOLDOWN_NS if distinct >= PLATEAU_MINIMUM else None
    blocked = retry is not None and now_ns < retry
    state = "cooldown" if blocked else "reprobe" if retry is not None else "open"
    return {"state": state, "blocked": blocked, "distinct_vetoes": distinct, "retry_at_ns": retry}
