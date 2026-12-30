"""Finite, read-only timing check for an already identified hourly rate.

Call only after validating the exact lease, lock, hardware, lifecycle, queue
and both inventories. This module has no network, provisioning or cost path.
Unknowns are terminal. Reaching a window boundary never authorizes work.
"""

from dataclasses import dataclass
from enum import Enum

from .dream_match import need

SECOND = 1_000_000_000


class Step(Enum):
    FAIL = "reject"
    MORE = "observe"
    BOUNDARY = "new-window"
    PAIR = "rate-pair-only"


@dataclass(frozen=True)
class Sample:
    # Completed read, all times relative to the checker's first monotonic tick.
    elapsed_ns: int
    wall_ns: int
    booking_age_ns: int
    submitted_age_ns: int
    bound: bool
    listed: bool
    metered: bool
    micros_per_hour: int


def compatible():
    """All trace classes that produce V287's five pending lines and final error.

    A valid ID on one side and no ID on the other is distinct from neither.
    A positive reading may be preceded only by zero readings. The diagnostic
    does not distinguish an absent first inventory from a late positive.
    """
    classes = []
    for position in range(6):
        for rest in (False, True):
            for graph in (False, True):
                for positive in (False, True):
                    if positive:
                        if position != 5:
                            continue
                    elif graph:
                        # Both sides would add a sixth pending line. Graph
                        # alone at zero would instead raise an earlier error.
                        continue
                    classes.append([position, rest, graph, positive])
    return classes


def _check(readings, quote):
    need(
        type(quote) is int
        and 0 < quote <= 700000
        and type(readings) is tuple
        and 0 < len(readings) <= 18,
        "unbounded observation",
    )
    anchor = previous = None
    stable = 0
    confirmed = None
    state = None
    for i, x in enumerate(readings):
        need(
            state is not Step.PAIR
            and type(x) is Sample
            and x.bound is True
            and x.listed is True
            and x.metered is True,
            "unbound or repeated",
        )
        need(
            all(
                type(v) is int and v >= 0
                for v in (
                    x.elapsed_ns,
                    x.wall_ns,
                    x.booking_age_ns,
                    x.submitted_age_ns,
                    x.micros_per_hour,
                )
            ),
            "invalid clock or rate",
        )
        need(
            x.elapsed_ns < 105 * SECOND
            and x.wall_ns < 105 * SECOND
            and x.booking_age_ns < 110 * SECOND
            and x.submitted_age_ns < 120 * SECOND
            and abs(x.wall_ns - x.elapsed_ns) < 3 * SECOND,
            "expired observations",
        )
        if previous is not None:
            dt = x.elapsed_ns - previous.elapsed_ns
            dw = x.wall_ns - previous.wall_ns
            need(
                dt >= 3 * SECOND
                and dw > 0
                and abs(dw - dt) < 3 * SECOND
                and x.submitted_age_ns - previous.submitted_age_ns == dt
                and x.booking_age_ns - previous.booking_age_ns == dw,
                "unrelated clocks",
            )
        if i % 6 == 0:
            anchor = previous.elapsed_ns if previous else 0
            stable = 0
        need(x.elapsed_ns - anchor < 35 * SECOND, "expired window")
        previous = x
        if not x.micros_per_hour:
            need(confirmed is None, "rate decreased to zero")
            stable = 0
        else:
            need(
                quote <= x.micros_per_hour <= quote + 50000
                and confirmed in (None, x.micros_per_hour),
                "partial or changed rate",
            )
            confirmed = x.micros_per_hour
            stable += 1
        if stable == 2:
            state = Step.PAIR
        elif i == 17:
            state = Step.FAIL
        elif i % 6 == 5:
            state = Step.BOUNDARY
        else:
            state = Step.MORE
    return state


def read_step(readings, quote):
    """Caller preserves the complete immutable prefix, never just the last window."""
    try:
        return _check(readings, quote)
    except ValueError:
        return Step.FAIL
