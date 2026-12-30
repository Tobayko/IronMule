"""Compare first-hit searches under a common time envelope.

An unused part of a slot is available only after validating its response.
These offline costs are durations of the historical measurements. They
are not rental approvals or measurements of a serving process.
"""

from dataclasses import dataclass
from math import factorial

from .trial_forecast import Result
from .trial_history import integer, require
from .trial_portfolio import Portfolio, Search


@dataclass(frozen=True, slots=True)
class Window:
    slots: int
    cap_ns: int
    allowance_ns: int

    def __post_init__(self):
        require(
            integer(self.slots, 1, 12)
            and integer(self.cap_ns, 1, 2**58)
            and integer(self.allowance_ns, 0, 2**62)
        )

    def open(self, spent, used):
        require(integer(spent, 0, self.allowance_ns) and integer(used, 0, self.slots))
        return used < self.slots and self.allowance_ns - spent >= self.cap_ns


def play(history, menu, window, rule, purchase):
    """Stop at a validated hit, exhaustion or the reservation boundary."""
    require(
        type(history) is Portfolio
        and type(window) is Window
        and type(menu) is tuple
        and 1 <= len(menu) <= 12
        and history.model.cap_ns == window.cap_ns
        and callable(purchase)
    )
    slots = min(window.slots, len(menu))
    # Search has its own hard slot ceiling. The tighter time bound below
    # precedes even the request for a ticket.
    search = Search(
        history, menu, mode=rule, slots=slots, allowance_ns=window.cap_ns * slots
    )
    require(search.limit == (1 if rule == "fixed" else slots))
    used = spent = 0
    trace = []
    hit = False
    while window.open(spent, used) and not hit and not search.paused:
        ticket = search.request()
        require(
            ticket is not None
            and ticket.ordinal == used
            and ticket.reserved_ns == window.cap_ns
        )
        try:
            row = purchase(ticket)
            correction = search.observe(ticket.ticket, row)
        except Exception:
            search.cancel()
            raise
        spent += row.elapsed_ns
        used += 1
        trace.append((ticket.index, ticket.ticket, spent, search.chain, correction))
        hit = row.passed
    require(
        spent <= window.allowance_ns and not search.cancelled and search.pending is None
    )
    if hit:
        cause = "hit"
    elif search.paused:
        cause = "fixed" if rule == "fixed" else "exhausted"
    else:
        cause = "insufficient_time"
    return {
        "hit": hit,
        "used": used,
        "elapsed_ns": spent,
        "reason": cause,
        "trace": trace,
    }


def _menu(results, window):
    require(
        type(window) is Window
        and type(results) is tuple
        and 1 <= len(results) <= 12
        and all(type(r) is Result and r.elapsed_ns <= window.cap_ns for r in results)
        and len({r.domain for r in results}) == 1
        and len({r.proposal.source for r in results})
        == len({r.image for r in results})
        == len(results)
    )


def evaluate(results, window, order):
    """Replay one predetermined order without looking ahead to the next cost."""
    _menu(results, window)
    require(
        type(order) is tuple
        and len(order) == len(results)
        and all(integer(i, 0, len(results) - 1) for i in order)
        and len(set(order)) == len(order)
    )
    spent = used = 0
    for i in order:
        if not window.open(spent, used):
            break
        row = results[i]
        spent += row.elapsed_ns
        used += 1
        if row.passed:
            return True, used, spent
    return False, used, spent


def uniform(results, window):
    """Integrate all permutations by merging paths with the same unpaid subset.

    Each subset has a fixed elapsed time. Only all-failure prefixes are
    merged. A terminal prefix stands for every ordering of its unused tail.
    """
    _menu(results, window)
    n = len(results)
    distribution = {}

    def stop(hit, trials, time, multiplicity):
        key = hit, trials, time
        distribution[key] = distribution.get(key, 0) + multiplicity * factorial(
            n - trials
        )

    states = {0: (0, 1)}
    for used in range(n + 1):
        next_rows = {}
        for mask, (time, paths) in states.items():
            if used == n or not window.open(time, used):
                stop(False, used, time, paths)
                continue
            for i, row in enumerate(results):
                bit = 1 << i
                if mask & bit:
                    continue
                new = time + row.elapsed_ns
                if row.passed:
                    stop(True, used + 1, new, paths)
                else:
                    key = mask | bit
                    observed, count = next_rows.get(key, (new, 0))
                    require(observed == new)
                    next_rows[key] = new, count + paths
        states = next_rows
    require(not states and sum(distribution.values()) == factorial(n))
    return distribution
