"""An exclusive CPU wall ledger with separate, non-additive CPU clocks.

A sample brackets the process clock by two caller-thread readings and
two wall readings. Report the wall charge of clock sampling separately.
Neither the process clock nor a difference between two of these clocks
is a measurement of GIL contention, device idle time or critical path.
"""

from .trial_history import require

KEYS = ("wall_enter", "thread_enter", "process", "thread_leave", "wall_leave")
LIMIT = 512


def _clock(mark):
    require(
        type(mark) is list
        and len(mark) == len(KEYS)
        and all(type(x) is int and 0 <= x < 1 << 63 for x in mark)
    )
    a, b, p, c, d = mark
    require(a <= d and b <= c)
    return a, b, p, c, d


def ledger(names, readings):
    """Charge each gap once. Never count sampled CPU work as additional wall time."""
    require(
        type(names) is tuple
        and 0 < len(names) <= LIMIT
        and all(
            type(n) is str and n.isascii() and n.isidentifier() and len(n) <= 48
            for n in names
        )
        and len(set(names)) == len(names)
    )
    require(type(readings) is list and len(readings) == 1 + len(names))
    stamps = tuple(map(_clock, readings))
    spans = {}
    for name, left, right in zip(names, stamps[:-1], stamps[1:], strict=True):
        require(left[4] < right[0] and left[3] <= right[1] and left[2] <= right[2])
        spans[name] = {
            "wall_ns": right[0] - left[4],
            "process_ns": right[2] - left[2],
            "thread_low_ns": right[1] - left[3],
            "thread_high_ns": right[3] - left[1],
        }
    sampled = sum(stop - start for start, _, _, _, stop in stamps)
    first, last = stamps[0], stamps[-1]
    wall = last[4] - first[0]
    cpu = last[2] - first[2]
    require(
        sum(s["wall_ns"] for s in spans.values()) + sampled == wall
        and sum(s["process_ns"] for s in spans.values()) == cpu
    )
    return {
        "elapsed_ns": wall,
        "sampled_wall_ns": sampled,
        "process_ns": cpu,
        "thread_low_ns": last[1] - first[3],
        "thread_high_ns": last[3] - first[1],
        "phases": spans,
    }


def combine(names, groups):
    """Analyze a sequence on one worker, including every between-call gap."""
    require(type(groups) is list and 0 < len(groups) <= LIMIT)
    reports = []
    between = 0
    outside = 0
    previous = None
    for marks in groups:
        record = ledger(names, marks)
        if previous is not None:
            require(
                previous[4] <= marks[0][0]
                and previous[3] <= marks[0][1]
                and previous[2] <= marks[0][2]
            )
            between += marks[0][0] - previous[4]
            outside += marks[0][2] - previous[2]
        previous = marks[-1]
        reports.append(record)
    start, stop = groups[0][0], groups[-1][-1]
    wall = stop[4] - start[0]
    proc = stop[2] - start[2]
    spans = {k: sum(r["phases"][k]["wall_ns"] for r in reports) for k in names}
    sampling = sum(r["sampled_wall_ns"] for r in reports)
    require(
        sum(spans.values()) + between + sampling == wall
        and sum(r["process_ns"] for r in reports) + outside == proc
    )
    return {
        "elapsed_ns": wall,
        "sampled_wall_ns": sampling,
        "between_wall_ns": between,
        "phases_wall_ns": spans,
        "process_ns": proc,
        "between_process_ns": outside,
        "thread_low_ns": stop[1] - start[3],
        "thread_high_ns": stop[3] - start[1],
        "records": reports,
    }
