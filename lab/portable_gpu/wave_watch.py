"""Validate inter-wave HTTP worker readings independently of the search score."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations, product

from ironmule import arrival_policy, layout_policy, mixed_policy, wave_policy
from ironmule._experience_store import encode
from ironmule.factual_gate import MAX_TOKENS

from . import arrival_watch

SHORT_FIELDS = ("moe_short_triples", "moe_short_quads")
SHORT_MMQ_FIELDS = ("short_mmq_start", "short_mmq_calls")
PAIR_FIELDS = ("pair_checks", "pair_waits", "pair_caught", "pair_max_us")
ODD_FIELDS = ("odd_checks", "odd_waits", "odd_caught", "odd_max_us")
LATE_PAIR_FIELDS = ("moe_late_pair_checks", "moe_late_pairs")
JOIN_FIELDS = ("moe_join_steps", "moe_join_early", "moe_join_late")
PAIR_RENDEZVOUS = "first-long-v1"
LEAD = mixed_policy.LEAD


def lead_enabled(scope, plan):
    runtime = scope.get("runtime")
    marked = isinstance(runtime, dict) and "mixed_lead" in runtime
    if marked and (runtime["mixed_lead"] not in (LEAD, mixed_policy.DEEP, mixed_policy.SPLIT)
                   or runtime.get("mixed_policy") != mixed_policy.VERSION):
        raise ValueError("unknown mixed lead protocol")
    if not plan or "lead" not in plan:
        return False
    lead = plan["lead"]
    if (not marked or runtime.get("group_equal_prompts") is not True or not arrival_policy.enabled(scope)
            or type(lead) is not int or lead not in (1, 2, 3) or "short" in plan
            or type(plan.get("layout")) is not dict or type(plan.get("triple")) is not int or plan["triple"] != 0):
        raise ValueError("unbound mixed lead plan")
    if (lead == 2 and runtime["mixed_lead"] == LEAD
            or lead == 3 and (runtime["mixed_lead"] != mixed_policy.SPLIT or not short_mmq_enabled(scope, plan))):
        raise ValueError("unbound mixed lead plan")
    return True


def lead_minimum(plan):
    # This HTTP protocol has exactly 16 slots. Mode 2 needs over a quarter of them.
    return 5 if plan.get("lead") == 2 else 2


def _lead_capacity(previous, current, lengths, leads, pairs, *, pending=2, max_initial=15):
    # FIFO receipts identify group sizes, not which prompts were pending at
    # the first engine admission. Streamed requests can join before that call.
    before, after = previous["arrivals"], current["arrivals"]
    groups = after["groups"] - before["groups"]
    if not 1 <= groups <= len(lengths):
        raise ValueError("invalid lead group coverage")
    minimum = []
    pair_capacity = larger = 0
    for event in after["events"][-groups:]:
        initial = event["depth"] + event["joined"] + event.get("drained", 0)
        total = initial + event["streamed"]
        pair_capacity += total // 2
        if total >= pending and initial <= max_initial:
            minimum.append(max(initial, pending))
            larger += int(total > 2)
    short = Counter(n for n in lengths if 2 <= n <= 64)
    # Each lead needs a disjoint pair of distinct lengths and an entirely
    # short initial queue. A two-request group cannot also supply a pair.
    if (leads > len(minimum) or sum(sorted(minimum)[:leads]) > short.total()
            or leads > short.total() - max(short.values(), default=0)
            or pairs + max(0, leads - larger) > pair_capacity):
        raise ValueError("impossible mixed lead dispatch")


def short_limit(scope, plan):
    """Keep the former long-triple bound independent of the short prefill experiment."""
    runtime = scope.get("runtime")
    mixed = isinstance(runtime, dict) and "mixed_policy" in runtime
    if mixed and runtime["mixed_policy"] not in (mixed_policy.LEGACY, mixed_policy.VERSION):
        raise ValueError("unknown mixed prefill policy")
    if not plan or "short" not in plan:
        return 0
    if (not mixed or runtime.get("group_equal_prompts") is not True or not arrival_policy.enabled(scope)
            or type(plan["short"]) is not int or plan["short"] not in (3, 4)
            or type(plan.get("layout")) is not dict or type(plan.get("triple")) is not int or plan["triple"] != 0):
        raise ValueError("unbound short prefill plan")
    return plan["short"]


def short_mmq_enabled(scope, plan):
    runtime = scope.get("runtime")
    marked = isinstance(runtime, dict) and "mixed_cuda" in runtime
    if marked and (runtime["mixed_cuda"] != layout_policy.SHORT_CUDA or runtime.get("mixed_policy") != mixed_policy.VERSION
                   or not wave_policy.enabled(scope)):
        raise ValueError("unknown short MMQ protocol")
    layout = (plan or {}).get("layout")
    if layout is None:
        return False
    if type(layout) is not dict or ("short_bits" in layout) != marked:
        raise ValueError("unbound short MMQ layout")
    return marked


def short_mmq_snapshot(prefill, enabled):
    if not enabled:
        if any(key in prefill for key in SHORT_MMQ_FIELDS):
            raise ValueError("unexpected short MMQ counters")
        return None
    start, calls = (prefill.get(key) for key in SHORT_MMQ_FIELDS)
    if not (type(start) is type(calls) is int and 0 <= start <= calls < 2**63):
        raise ValueError("missing or invalid short MMQ counters")
    return start, calls


def pair_rendezvous_enabled(scope, plan, *, compact):
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or "prefill_rendezvous" not in runtime:
        return False
    if (runtime["prefill_rendezvous"] != PAIR_RENDEZVOUS
            or runtime.get("stream_dispatch") != arrival_policy.NATIVE_FIRST
            or not arrival_policy.enabled(scope)):
        raise ValueError("unbound prefill rendezvous protocol")
    # G1 has no layout or native-first dispatch timeline, but shares the bound
    # runtime and takes the same engine path on paired compact requests.
    arrival_policy.native_first(scope, plan)
    mapping = (plan or {}).get("gather_map")
    return compact and (mapping is None or mapping[0] == 0)


def _initial_width(row):
    return row["depth"] + row["joined"] + row.get("drained", 0)


def _pair_capacity(events):
    singletons = [row for row in events if _initial_width(row) == 1]
    return len(singletons), sum(row["streamed"] > 0 for row in singletons)


def _rendezvous_reading(state, enabled, count, fields, label):
    prefill = state.get("prefill") or {}
    if not enabled:
        if any(field in prefill for field in fields):
            raise ValueError(f"unexpected {label} counters")
        return None
    if not count and not prefill:
        return None
    values = tuple(prefill.get(field) for field in fields)
    checks, waits, caught, max_us = values
    if (any(type(value) is not int for value in values)
            or not 0 <= caught <= waits <= checks <= count
            or not 0 <= max_us <= 2000 or not waits and max_us or caught and not max_us):
        raise ValueError(f"missing or invalid {label} counters")
    return values


def pair_rendezvous_snapshot(state, enabled, count):
    values = _rendezvous_reading(state, enabled, count, PAIR_FIELDS, "prefill rendezvous")
    if values is None:
        return None
    checks, _, caught, _ = values
    trace = state["arrivals"]
    events = trace["events"]
    earlier = trace["groups"] - len(events)
    singletons, catchable = _pair_capacity(events)
    if checks > earlier + singletons or caught > earlier + catchable:
        raise ValueError("prefill rendezvous exceeds FIFO singleton coverage")
    return values


def _rendezvous_delta(before, after, label):
    checks, waits, caught, max_increase = (b - a for a, b in zip(before, after, strict=True))
    if not 0 <= caught <= waits <= checks or max_increase < 0 or not waits and max_increase:
        raise ValueError(f"invalid {label} change")
    return checks, caught


def _pair_rendezvous_wave(previous, current, *, enabled, copy):
    before, after = (pair_rendezvous_snapshot(state, enabled, state["requests"]["completed"])
                     for state in (previous, current))
    if not enabled:
        return
    checks, caught = _rendezvous_delta(before, after, "prefill rendezvous")
    if not copy and checks:
        raise ValueError("prefill rendezvous used on mixed short wave")
    first, last = (state["arrivals"] for state in (previous, current))
    groups = last["groups"] - first["groups"]
    if not 1 <= groups <= len(last["events"]):
        raise ValueError("invalid prefill rendezvous group coverage")
    singletons, catchable = _pair_capacity(last["events"][-groups:])
    if checks > singletons or caught > catchable:
        raise ValueError("prefill rendezvous exceeds per-wave FIFO singleton coverage")


def _odd_capacity(events):
    eligible = [row for row in events if _initial_width(row) in range(3, 16, 2) and row["waited_us"] == 0]
    return len(eligible), sum(row["streamed"] > 0 for row in eligible)


def odd_rendezvous_snapshot(state, enabled, count):
    values = _rendezvous_reading(state, enabled, count, ODD_FIELDS, "odd prefill rendezvous")
    if values is None:
        return None
    checks, _, caught, _ = values
    trace = state["arrivals"]
    events = trace["events"]
    earlier = trace["groups"] - len(events)
    # Each older group accounts for at least one request. To qualify, an
    # odd check accounts for two more, and a catch for at least three more.
    extra = count - earlier - sum(_initial_width(row) + row["streamed"] for row in events)
    eligible, catchable = _odd_capacity(events)
    earlier_catches = max(0, caught - catchable)
    earlier_checks = max(earlier_catches, checks - eligible)
    if earlier_checks > earlier or 2 * earlier_checks + earlier_catches > extra:
        raise ValueError("odd prefill rendezvous exceeds FIFO odd-prefix coverage")
    return values


def _odd_rendezvous_wave(previous, current, *, enabled, copy):
    before, after = (odd_rendezvous_snapshot(state, enabled, state["requests"]["completed"])
                     for state in (previous, current))
    if not enabled:
        return
    checks, caught = _rendezvous_delta(before, after, "odd prefill rendezvous")
    if checks and not copy:
        raise ValueError("odd prefill rendezvous used outside an eligible copy wave")
    first, last = (state["arrivals"] for state in (previous, current))
    groups = last["groups"] - first["groups"]
    if not 1 <= groups <= len(last["events"]):
        raise ValueError("invalid odd prefill rendezvous group coverage")
    eligible, catchable = _odd_capacity(last["events"][-groups:])
    if checks > eligible or caught > catchable:
        raise ValueError("odd prefill rendezvous exceeds per-wave FIFO odd-prefix coverage")


def late_pair_snapshot(state, enabled, count):
    """Bound even a truncated FIFO history without crediting it as a new catch."""
    prefill = state.get("prefill") or {}
    if not count and not prefill:
        return
    fields = {key for key in prefill if key.startswith("moe_late")}
    if fields != (set(LATE_PAIR_FIELDS) if enabled else set()):
        raise ValueError("unexpected or missing late pair counters")
    if not enabled:
        return
    checks, caught = (prefill[key] for key in LATE_PAIR_FIELDS)
    if (type(checks) is not int or type(caught) is not int or not 0 <= caught <= checks < 2**63
            or 3 * checks + caught > count or checks + caught > prefill["calls"]
            or 298 * (checks + caught) > prefill["rows"]):
        raise ValueError("invalid late pair counters")
    trace = state["arrivals"]
    earlier = trace["groups"] - len(trace["events"])
    spare = count - earlier
    possible = catchable = 0
    for row in trace["events"]:
        prefix = _initial_width(row)
        total = prefix + row["streamed"]
        spare -= total
        packet = (row.get("early") or {}).get("sent", 0)
        if (row.get("partial") is None and 1 <= prefix <= 3 <= total
                and (prefix == 3 or prefix + packet <= 3)):
            possible += 1
            catchable += total >= 4 and (prefix < 3 or packet <= 1)
    # Each older group accounts for at least one request. A check takes
    # two additional members and its second pair takes one more.
    old_catches = max(0, caught - catchable)
    old_checks = max(old_catches, checks - possible)
    if old_checks > earlier or 2 * old_checks + old_catches > spare:
        raise ValueError("late pair exceeds FIFO coverage")


def _late_pair_shapes(row, measured):
    """Enumerate possible first admissions, respecting indivisible join writes."""
    prefix = _initial_width(row)
    total = prefix + row["streamed"]
    packet = (row.get("early") or {}).get("sent", 0)
    if not 1 <= prefix <= total <= 16 or row.get("partial") is not None:
        raise ValueError("invalid late pair FIFO group")
    for width in range(prefix, total + 1):
        if prefix < width < prefix + packet:
            continue
        # A first poll that already enlarged three to four cannot supply
        # the same newcomer again after the first two requests got tokens.
        single = int(prefix == 1 and width > prefix)
        odd = int(prefix > 1 and prefix % 2 and width > prefix)
        if width != 3 or not measured:
            for pairs in range(width // 2, width // 2 + (total - width) // 2 + 1):
                yield 0, 0, single, odd, pairs
        if width == 3:
            # A miss consumes one pair and one singleton. A catch requires
            # exactly one new member at the poll. More may arrive later.
            for pairs in range(1, 2 + (total - 3) // 2):
                yield 1, 0, single, odd, pairs
            if total >= 4 and (prefix < 3 or packet <= 1):
                for pairs in range(2, 3 + (total - 4) // 2):
                    yield 1, 1, single, odd, pairs


def _late_pair_wave(previous, current, requests, calls, rows, *, enabled, copy, measured):
    for state in (previous, current):
        late_pair_snapshot(state, enabled, state["requests"]["completed"])
    if not enabled:
        return
    a, b = previous["prefill"], current["prefill"]
    checks, caught = (_delta(a, b, field, len(requests) // 3) for field in LATE_PAIR_FIELDS)
    if (not copy or current["argmax_on_device"] is not True
            or any(r["prompt_tokens"] != 149 or any(r.get(k) for k in (
                "hardware_probe", "cached_tokens", "cache_hit", "reused")) for r in requests)):
        if checks or caught:
            raise ValueError("late pair outside a cold long copy wave")
        return
    first, last = previous["arrivals"], current["arrivals"]
    groups = last["groups"] - first["groups"]
    if (not 1 <= groups <= min(len(requests), len(last["events"])) or caught > checks
            or checks + caught > calls or rows != 298 * calls):
        raise ValueError("invalid late pair wave coverage")
    events = last["events"][-groups:]

    def admission_bounds(fields, available):
        # The existing rendezvous reports both immediate joins and timed
        # catches. Each timed miss leaves the initial prefix untouched.
        attempts, waits, hits = (_delta(a, b, key, available) for key in fields[:3])
        if measured and attempts != available:
            raise ValueError("missing first admission before late pair poll")
        return range(attempts - waits + hits, available - waits + hits + 1)

    single = admission_bounds(PAIR_FIELDS, sum(_initial_width(r) == 1 for r in events))
    odd = admission_bounds(ODD_FIELDS, sum(_initial_width(r) in range(3, 16, 2) for r in events))
    # At most sixteen requests. Assign each check and each pair to one
    # command, including disjoint commands in the same HTTP wave.
    states = {(0, 0, 0, 0, 0)}
    for row in events:
        options = set(_late_pair_shapes(row, measured))
        states = {(c + x, h + y, s + u, o + v, p + z)
                  for c, h, s, o, p in states for x, y, u, v, z in options
                  if c + x <= checks and h + y <= caught and p + z <= calls}
    if not any((c, h, p) == (checks, caught, calls) and s in single and o in odd
               for c, h, s, o, p in states):
        raise ValueError("impossible late pair assignment")


def late_pair_report(arm, scope):
    """Supply the four-client partition of a replayed candidate to load memory."""
    from ironmule import load_memory

    if arm["name"] != "B" or "late_pair_dispatch" not in scope["runtime"] or not scope.get("strategy"):
        raise ValueError("unassigned four-way report")
    active = arrival_policy.late_pair_dispatch(scope, scope["strategy"])
    previous = arm["before"]
    data = {"late_pair_enabled": active, "late_pair_checks": [], "late_pair_catches": [],
            "late_pair_calls": [], "late_pair_rows": []}
    for wave in arm["result"]["copy_waves"]:
        current = wave["worker"]
        if wave["width"] == 4:
            if len(wave["requests"]) != 4:
                raise ValueError("wrong four-way width")
            a, b = previous["prefill"], current["prefill"]
            calls, rows = _delta(a, b, "calls", 2), _delta(a, b, "rows", 596)
            _late_pair_wave(previous, current, wave["requests"], calls, rows,
                            enabled=active, copy=True, measured=True)
            data["late_pair_checks"].append(_delta(a, b, "moe_late_pair_checks", 1))
            data["late_pair_catches"].append(_delta(a, b, "moe_late_pairs", 1))
            data["late_pair_calls"].append(calls)
            data["late_pair_rows"].append(rows)
        previous = current
    counts = data["late_pair_calls"]
    load_memory._late_counts({"4": dict(data, waves=4, requests=16, prefill_pairs=sum(counts),
                                        grouped=2 * sum(counts), ungrouped=16 - 2 * sum(counts),
                                        incompletely_grouped_waves=sum(n < 2 for n in counts))}, active)
    return data


def _delta(before, after, key, limit):
    a, b = before.get(key, 0), after.get(key, 0)
    if (key in before) != (key in after) or not (
            type(a) is type(b) is int and 0 <= a <= b < 2**63 and b - a <= limit):
        raise ValueError(f"invalid per-wave counter: {key}")
    return b - a


def _bin_widths(events):
    # A streamed job can join the first cohort before the initial prefill.
    # At least two more must arrive after this cohort has emitted a token.
    widths = []
    for row in events:
        width, streamed = _initial_width(row), row["streamed"]
        if width >= 1 and streamed >= 2 and 4 <= width + streamed <= 16:
            widths.append(max(width, 2))
    return widths


def bin_snapshot(state, enabled, count):
    prefill = state.get("prefill") or {}
    if not count and not prefill:
        return
    fields = {key for key in prefill if key.startswith("moe_bin")}
    if fields != ({"moe_bin_moves"} if enabled else set()):
        raise ValueError("unexpected or missing mixed bin counters")
    if not enabled:
        return
    moves = prefill["moe_bin_moves"]
    if type(moves) is not int or not 0 <= moves < 2**63 or moves > count // 4:
        raise ValueError("invalid mixed bin counter")
    trace = state["arrivals"]
    events = trace["events"]
    earlier = trace["groups"] - len(events)
    # Each older group accounts for at least one request. A move consumes
    # at least three more. Remaining groups must be witnessed in the ring.
    extra = count - earlier - sum(_initial_width(row) + row["streamed"] for row in events)
    if moves > len(_bin_widths(events)) + min(earlier, extra // 3):
        raise ValueError("mixed bin moves exceed FIFO coverage")


def _bin_feasible(widths, lengths, moves):
    """Find disjoint short cohorts without assuming HTTP arrival order."""
    if len(widths) < moves:
        return False
    short = Counter(n for n in lengths if 2 <= n <= 64)
    # Each move needs the same maximum in both cohorts and one strictly
    # shorter late prompt. Additional requests may stream after the move.
    pairs = sorted(n for n, count in short.items() for _ in range(count // 2))
    for maxima in combinations(pairs, moves):  # at most C(8, 4) combinations
        remaining = short.copy()
        limits = []
        # Assign smaller initial cohorts to tighter limits. Any other
        # assignment only increases the number of short prompts required.
        for width, n in zip(sorted(widths)[:moves], maxima, strict=True):
            remaining[n] -= 2
            limits.extend([n - 1] + [n] * (width - 1))
        available = sorted(remaining.elements())
        if len(available) >= len(limits) and all(
                n <= limit for n, limit in zip(available, sorted(limits), strict=False)):
            return True
    return False


def _bin_wave(previous, current, *, enabled, copy, lengths, requests):
    for state in (previous, current):
        bin_snapshot(state, enabled, state["requests"]["completed"])
    if not enabled:
        return
    maximum = 0 if copy or any(r.get("hardware_probe") for r in requests) else len(lengths) // 4
    moves = _delta(previous["prefill"], current["prefill"], "moe_bin_moves", maximum)
    if not moves:
        return
    first, last = previous["arrivals"], current["arrivals"]
    groups = last["groups"] - first["groups"]
    if (not 1 <= groups <= len(last["events"])
            or not _bin_feasible(_bin_widths(last["events"][-groups:]), lengths, moves)):
        raise ValueError("impossible per-wave mixed bin moves")


def _cohort_ranges(events, target):
    # Before the first prefill the engine may take some streamed jobs.
    # Subsequent arrivals are optional and cannot change that first width.
    for event in events:
        initial = _initial_width(event)
        total = initial + event["streamed"]
        low, high = max(initial, target - 1), min(total, target + 1)
        if 1 <= initial <= total <= 16 and low <= high:
            yield low, high, total


def cohort_snapshot(state, target, count):
    prefill = state.get("prefill") or {}
    if not count and not prefill:
        return
    fields = {key for key in prefill if key.startswith("moe_cohort")}
    if fields != ({"moe_cohort_deferrals"} if target is not None else set()):
        raise ValueError("unexpected or missing mixed cohort counters")
    if target is None:
        return
    deferred = prefill["moe_cohort_deferrals"]
    if (type(deferred) is not int or not 0 <= deferred < 2**63 or deferred > count // (target - 1)
            or deferred > prefill.get("calls", 0)):
        raise ValueError("invalid mixed cohort deferrals")
    trace = state["arrivals"]
    events = trace["events"]
    earlier = trace["groups"] - len(events)
    extra = count - earlier - sum(_initial_width(row) + row["streamed"] for row in events)
    # At most one deferral in each group, requiring at least target-1
    # requests, including the one already charged to every expired group.
    if deferred > len(list(_cohort_ranges(events, target))) + min(earlier, extra // (target - 2)):
        raise ValueError("mixed cohort deferrals exceed FIFO coverage")


def _cohort_feasible(events, target, lengths, deferred, calls, rows):
    """Find disjoint first admissions consistent with the grouped token rows."""
    sizes = [_initial_width(event) + event["streamed"] for event in events]
    if (not 1 <= deferred <= calls or not 1 <= len(lengths) <= 16 or sum(sizes) != len(lengths)
            or any(not 2 <= n <= 64 for n in lengths)):
        return False

    @lru_cache(maxsize=1024)
    def assign(pending, remaining, pairs, tokens, capacity):
        if not pending:
            return pairs <= capacity and _feasible(remaining, pairs, 0, tokens)
        if pairs < len(pending) or tokens <= 0:
            return False
        low, high, size = pending[0]
        available = Counter(remaining)
        for width in range(low, high + 1):
            # At most 16 slots. Distinct multisets suffice, since each
            # admission is sorted and HTTP order is independent of FIFO.
            for first in set(combinations(remaining, width)):
                counts = Counter(first)
                ready = sum(n // 2 for n in counts.values())
                if len(counts) < 2 or not 1 <= ready <= pairs or 2 * ready == width:
                    continue
                left = available - counts
                consumed = sum(length * (n // 2) * 2 for length, n in counts.items())
                # Each odd leftover can pair only with a matching later
                # request in this group. Otherwise it must stay a singleton.
                odd = [length for length, n in counts.items() if n % 2 and left[length]]
                for joined in range(min(size - width, len(odd), pairs - ready) + 1):
                    free = capacity - size // 2 + (size - width - joined) // 2
                    if pairs - ready - joined > free:
                        continue
                    for matched in combinations(odd, joined):
                        rest = tuple((left - Counter(matched)).elements())
                        if assign(pending[1:], rest, pairs - ready - joined,
                                  tokens - consumed - 2 * sum(matched), free):
                            return True
        return False

    capacity = sum(n // 2 for n in sizes)
    return any(assign(chosen, tuple(sorted(lengths)), calls, rows, capacity)
               for chosen in combinations(_cohort_ranges(events, target), deferred))


def _cohort_wave(previous, current, *, target, eligible, lengths, calls, rows):
    for state in (previous, current):
        cohort_snapshot(state, target, state["requests"]["completed"])
    if target is None:
        return
    limit = min(calls, len(lengths) // (target - 1)) if eligible else 0
    deferred = _delta(previous["prefill"], current["prefill"], "moe_cohort_deferrals", limit)
    if not deferred:
        return
    first, last = previous["arrivals"], current["arrivals"]
    groups = last["groups"] - first["groups"]
    if (not 1 <= groups <= len(last["events"])
            or not _cohort_feasible(last["events"][-groups:], target, lengths, deferred, calls, rows)):
        raise ValueError("impossible per-wave mixed cohort deferrals")


def _join_groups(events, steps, early, late, *, expired=0, spare=0):
    """Choose distinct commands capable of supplying both reported cohorts.

    Some streamed requests may arrive before the first native prefill. At
    least two more must arrive on its next poll. Later stream joins need
    not participate in this decode.
    """
    if not (3 * steps <= early and 2 * steps <= late and early + late <= 16 * steps):
        return
    candidates = []
    for row in events:
        initial = _initial_width(row)
        minimum, size = max(initial, 3), initial + row["streamed"]
        maximum = size - 2
        # With no wait partner or secondary drain, first_us timestamps
        # the first stream join. If a frame was already received, no such
        # request could have participated in the first prefill.
        if (row["streamed"] and initial == row["depth"] and "dispatch" in row
                and row["first_us"] > row["dispatch"]["frame_us"]):
            maximum = min(maximum, initial)
        if 1 <= initial and minimum <= maximum and size <= 16:
            candidates.append((minimum, maximum, size))
    # One request has already been charged for each expired command. A hit
    # requires four more. The retained ring never exceeds 16 observations.
    for n in range(min(steps, len(candidates)) + 1):
        previous = steps - n
        if previous > min(expired, spare // 4):
            continue
        previous_size = min(16 * previous, spare + previous)
        for chosen in combinations(candidates, n):
            lower = 3 * previous + sum(low for low, _, _ in chosen)
            upper = previous_size - 2 * previous + sum(high for _, high, _ in chosen)
            capacity = previous_size + sum(size for _, _, size in chosen)
            if lower <= early <= upper and early + late <= capacity:
                yield chosen


def join_snapshot(state, enabled, count):
    prefill = state.get("prefill") or {}
    if not count and not prefill:
        return
    fields = {key for key in prefill if key.startswith("moe_join")}
    if fields != (set(JOIN_FIELDS) if enabled else set()):
        raise ValueError("unexpected or missing synchronized decode counters")
    if not enabled:
        return
    values = tuple(prefill[k] for k in JOIN_FIELDS)
    if (any(type(n) is not int or not 0 <= n < 2**63 for n in values)
            or values[1] + values[2] > count):
        raise ValueError("invalid synchronized decode counters")
    trace = state["arrivals"]
    events = trace["events"]
    expired = trace["groups"] - len(events)
    spare = count - expired - sum(_initial_width(r) + r["streamed"] for r in events)
    if (not 0 <= len(events) <= 16 or not 0 <= spare <= 15 * expired
            or next(_join_groups(events, *values, expired=expired, spare=spare), None) is None):
        raise ValueError("synchronized decode exceeds FIFO coverage")


def _join_pairs(lengths, calls, rows, cohorts, free):
    """Check cold, sorted prefill cohorts against the actual paired row count."""
    # The first and second admissions occupy consecutive separate KV ranges.
    # In each one every possible equal-length pair runs, leaving at most
    # one singleton of a given length. Other requests may stream later.
    if calls > free + sum(width // 2 for width in cohorts):
        return False
    counts = Counter(lengths)
    sizes = tuple(counts.values())
    for pairs in product(*(range(n // 2 + 1) for n in sizes)):
        if sum(pairs) != calls or 2 * sum(n * p for n, p in zip(counts, pairs, strict=True)) != rows:
            continue
        remaining = [n - 2 * p for n, p in zip(sizes, pairs, strict=True)]
        for singles in product(*(range(w % 2, w + 1, 2) for w in cohorts)):
            used = (sum(cohorts) - sum(singles)) // 2
            if not 0 <= calls - used <= free:
                continue
            # A length can fill at most one singleton per cohort. Fill each
            # largest demand from the lengths with the most copies left.
            available = remaining.copy()
            for demand in sorted(singles, reverse=True):
                available.sort(reverse=True)
                if demand and (demand > len(available) or available[demand - 1] == 0):
                    break
                for index in range(demand):
                    available[index] -= 1
            else:
                return True
    return False


def _join_feasible(events, steps, early, late, lengths, calls, rows):
    sizes = [_initial_width(r) + r["streamed"] for r in events]
    if not 1 <= sum(sizes) == len(lengths) <= 16 or not 1 <= steps <= len(lengths) // 5:
        return False
    capacity = sum(n // 2 for n in sizes)
    for chosen in _join_groups(events, steps, early, late):
        choices = [[(e, l) for e in range(low, high + 1) for l in range(2, size - e + 1)]
                   for low, high, size in chosen]
        for split in product(*choices):
            if sum(e for e, _ in split) != early or sum(l for _, l in split) != late:
                continue
            free = capacity - sum(size // 2 - (size - e - l) // 2
                                  for (_, _, size), (e, l) in zip(chosen, split, strict=True))
            cohorts = tuple(w for pair in split for w in pair)
            if _join_pairs(lengths, calls, rows, cohorts, free):
                return True
    return False


def _join_wave(previous, current, *, enabled, copy, requests, calls, rows):
    for state in (previous, current):
        join_snapshot(state, enabled, state["requests"]["completed"])
    if not enabled:
        return
    width = len(requests)
    steps, early, late = (_delta(previous["prefill"], current["prefill"], key, width) for key in JOIN_FIELDS)
    if not (steps or early or late):
        return
    # The frozen quality workload reports EOS in completion_tokens. Every
    # synchronized stream emits a second token.
    lengths = [r["prompt_tokens"] for r in requests]
    limits = [r.get("max_tokens", MAX_TOKENS) for r in requests]
    completions = [r["completion_tokens"] for r in requests]
    first, last = previous["arrivals"], current["arrivals"]
    groups = last["groups"] - first["groups"]
    if (copy or not 1 <= groups <= min(16, len(last["events"]))
            or any(r.get(key) for r in requests for key in ("hardware_probe", "reused", "cached_tokens", "cache_hit"))
            or any(type(n) is not int or not 2 <= n <= 64 for n in lengths + limits)
            or any(type(n) is not int or not 1 <= n <= cap for n, cap in zip(completions, limits, strict=True))
            or sum(n >= 2 for n in completions) < early + late
            or not _join_feasible(last["events"][-groups:], steps, early, late, lengths, calls, rows)):
        raise ValueError("impossible per-wave synchronized decode")


def _group_shapes(lengths, calls, triples, rows, *, short=0, quads=0, track_short=False, odd=False):
    # Lengths need not be unique or in admission order. Track possible short
    # MMQ batch counts for each assignment of same-length rectangles.
    options = {(0, 0, 0, 0, 0)}
    for length, count in Counter(lengths).items():
        if length <= 1:
            continue
        eligible = length <= 64 if short else 128 <= length <= 170
        if odd:
            eligible = 43 <= length <= 64
        short_pair, short_triple, short_quad = (track_short and 17 <= width * length <= 128
                                                for width in (2, 3, 4))
        possible = {(pairs + t + q, t, q, (2 * pairs + 3 * t + 4 * q) * length,
                     short_pair * pairs + short_triple * t + short_quad * q)
                    for q in range(min(count // 4, quads if eligible and short == 4 else 0) + 1)
                    for t in range(min((count - 4 * q) // 3, triples if eligible else 0) + 1)
                    for pairs in range((count - 4 * q - 3 * t) // 2 + 1)}
        options = {(a + x, b + y, c + z, d + w, i + j) for a, b, c, d, i in options for x, y, z, w, j in possible
                   if a + x <= calls and b + y <= triples and c + z <= quads and d + w <= rows}
    return {hits for a, b, c, d, hits in options if (a, b, c, d) == (calls, triples, quads, rows)}


def _feasible(lengths, calls, triples, rows, *, short=0, quads=0):
    return bool(_group_shapes(lengths, calls, triples, rows, short=short, quads=quads))


def _odd_feasible(events, lengths, calls, triples, rows):
    """Match cold, sorted first admissions without assuming HTTP request order.

    Each uninterrupted eligible run of three or more prompts uses
    exactly one triple if its size is odd. Later streams can start
    separate runs. FIFO records do not identify their engine steps.
    """
    if not 1 <= len(events) <= len(lengths) <= 16:
        return False
    commands = []
    for event in events:
        initial = _initial_width(event)
        total = initial + event["streamed"]
        if not 1 <= initial <= total <= 16:
            return False
        high = total
        if (initial == event["depth"] and event["streamed"] and "dispatch" in event
                and event["first_us"] > event["dispatch"]["frame_us"]):
            high = initial
        # A pre-reader write is one join_batch packet. The first
        # admission may miss all of it, but cannot take a strict prefix.
        packet = (event.get("early") or {}).get("sent", 0)
        if type(packet) is not int or not 0 <= packet <= event["streamed"]:
            return False
        commands.append((initial, high, total, packet))
    if sum(c[2] for c in commands) != len(lengths):
        return False
    commands.sort(reverse=True)

    @lru_cache(maxsize=2048)
    def assign(index, remaining, calls, triples, rows, free):
        if (not 0 <= triples <= calls or 2 * calls + triples > len(remaining)
                or not _group_shapes(remaining, calls, triples, rows, odd=True)):
            return False
        # No rectangle spans commands. Check remaining capacities before
        # enumerating lengths. Later streams may form separate admissions.
        try:
            slots = free + tuple(c[2] for c in commands[index:])
            arrival_watch._groups(slots, 2 * calls + triples, triples)
        except ValueError:
            return False
        if index == len(commands):
            return True
        low, high, total, packet = commands[index]
        for width in range(high, low - 1, -1):
            if low < width < low + packet:
                continue
            for first in set(combinations(remaining, width)):
                counts = Counter(first)
                grouped = wide = used = 0
                for length, count in counts.items():
                    triple = int(43 <= length <= 64 and count >= 3 and count % 2)
                    wide += triple
                    grouped += count // 2
                    used += length * (2 * (count // 2) + triple)
                if grouped > calls or wide > triples or used > rows:
                    continue
                rest = tuple((Counter(remaining) - counts).elements())
                if assign(index + 1, rest, calls - grouped, triples - wide, rows - used,
                          free + (total - width,)):
                    return True
        return False

    return assign(0, tuple(sorted(lengths)), calls, triples, rows, ())


def _odd_wave(previous, current, requests, calls, triples, rows):
    first, last = previous["arrivals"], current["arrivals"]
    groups = last["groups"] - first["groups"]
    lengths = [r["prompt_tokens"] for r in requests]
    if (not 1 <= groups <= min(16, len(last["events"]))
            or current["argmax_on_device"] is not True
            or any(r.get(key) for r in requests for key in ("hardware_probe", "reused", "cached_tokens", "cache_hit"))
            or not _odd_feasible(last["events"][-groups:], lengths, calls, triples, rows)):
        raise ValueError("impossible per-wave odd triple dispatch")


def _packet_wave(previous, current, requests, *, copy):
    """A complete cold command must take every equal-length pair before decode."""
    first, last = previous["arrivals"], current["arrivals"]
    groups = last["groups"] - first["groups"]
    # Called after FIFO replay, so only consider validated, newly served rows.
    if not arrival_watch.full_packet(last["events"][-groups:]):
        return False
    lengths = [r["prompt_tokens"] for r in requests]
    if (copy or groups != 1 or len(lengths) != 16 or current["argmax_on_device"] is not True
            or any(type(n) is not int or not 26 <= n <= 55 for n in lengths)
            or any(r.get(key) for r in requests for key in ("hardware_probe", "reused", "cached_tokens", "cache_hit"))):
        raise ValueError("ineligible full packet wave")
    # Pair only equal token counts. Neither a plausible number of rows nor
    # six arbitrary calls establish a fully packed factual command.
    pairs = {n: count // 2 for n, count in Counter(lengths).items()}
    rows = sum(2 * n * count for n, count in pairs.items())
    a, b = previous["prefill"], current["prefill"]
    if sum(pairs.values()) != 6 or _delta(a, b, "rows", sum(lengths)) != rows:
        raise ValueError("incomplete full packet pair coverage")
    return True


def _identity(reading):
    return encode({k: v for k, v in reading.items()
                   if k not in ("prefill", "requests", "compact", "admission", "arrivals")})


def _fixed(reading):
    return encode({k: v for k, v in reading["prefill"].items()
                   if k in ("mode", "enabled", "layout_start", "short_mmq_start")})


def _wave(previous, current, wave, plan, *, copy, scope=None, measured=False):
    requests = wave["requests"]
    width = len(requests)
    if (type(current) is not dict or _identity(previous) != _identity(current)
            or _fixed(previous) != _fixed(current)
            or previous["prefill"].keys() != current["prefill"].keys()):
        raise ValueError("wave identity changed")
    counts = {"completed": previous["requests"]["completed"] + width, "failed": 0, "cancelled": 0}
    if encode(current["requests"]) != encode(counts):
        raise ValueError("unrelated or incomplete wave")
    compact = _delta(previous, current, "compact", 2**63)
    expected = sum(r["completion_tokens"] for r in requests)
    if compact != (expected if current["argmax_on_device"] else 0):
        raise ValueError("wave compact decode mismatch")
    lengths = [r["prompt_tokens"] for r in requests]
    if scope is not None:
        compact_enabled = current["argmax_on_device"] is True
        rendezvous = pair_rendezvous_enabled(scope, plan, compact=compact_enabled)
        _pair_rendezvous_wave(previous, current, enabled=rendezvous,
                              copy=copy and all(length == 149 for length in lengths))
        parity = arrival_policy.parity_dispatch(scope, plan) and compact_enabled
        eligible_copy = (parity and copy and len(set(lengths)) == 1 and lengths[0] > 64
                         and not any(r.get("hardware_probe") for r in requests))
        _odd_rendezvous_wave(previous, current, enabled=parity, copy=eligible_copy)
    bins = wave_policy.load_enabled(scope or {}, plan) and plan.get("bins") == 1 and current["argmax_on_device"] is True
    _bin_wave(previous, current, enabled=bins, copy=copy, lengths=lengths, requests=requests)
    a, b = previous["prefill"], current["prefill"]
    short_mmq = "short_bits" in plan.get("layout", {})
    for prefill in (a, b):
        short_mmq_snapshot(prefill, short_mmq)
    short_launches = _delta(a, b, "short_mmq_calls", 0 if copy else 2**63)
    if short_mmq and not copy and any(not 26 <= length <= 55 for length in lengths):
        raise ValueError("invalid short MMQ quality prompt length")
    calls = _delta(a, b, "calls", width // 2)
    if ("moe_leads" in b) != ("lead" in plan):
        raise ValueError("mixed lead counter differs from plan")
    pending = lead_minimum(plan)
    leads = _delta(a, b, "moe_leads", 0 if copy else width // pending)
    if leads:
        _lead_capacity(previous, current, lengths, leads, calls, pending=pending,
                       max_initial=4 if plan.get("lead") == 3 else 15)
    odd = wave_policy.odd_enabled(scope or {}, plan)
    short = 3 if odd else plan.get("short", 0)
    if any((field in b) != bool(short) for field in SHORT_FIELDS) or (short and "moe_triples" in b):
        raise ValueError("short prefill counters differ from plan")
    triples = _delta(a, b, "moe_triples", calls if plan.get("triple") else 0)
    triples += _delta(a, b, "moe_short_triples", calls if short and not copy else 0)
    quads = _delta(a, b, "moe_short_quads", calls if short == 4 and not copy else 0)
    prompts = _delta(a, b, "prompts", width)
    rows = _delta(a, b, "rows", sum(lengths))
    groups = _group_shapes(lengths, calls, triples, rows, short=short, quads=quads,
                           track_short=short_mmq and not copy, odd=odd)
    if (2 * calls + triples + 2 * quads != prompts
            or not groups or calls and not b["enabled"]):
        raise ValueError("impossible grouped HTTP wave")
    if odd and not copy:
        _odd_wave(previous, current, requests, calls, triples, rows)
    _late_pair_wave(previous, current, requests, calls, rows, copy=copy, measured=measured,
                    enabled=arrival_policy.late_pair_dispatch(scope or {}, plan))
    stagger = wave_policy.stagger_enabled(scope or {}, plan) and current["argmax_on_device"] is True
    _cohort_wave(previous, current, target=plan.get("cohort") if stagger else None,
                 eligible=not copy and not any(r.get("hardware_probe") for r in requests),
                 lengths=lengths, calls=calls, rows=rows)
    _join_wave(previous, current, enabled=stagger and plan.get("join") == 1, copy=copy,
               requests=requests, calls=calls, rows=rows)
    if short_launches:
        singles = width - prompts
        # 39 layers were observed in the fused path. The pinned 35B trunk
        # has 40 layers and at most one matching routed fusion per layer.
        if not 39 * (singles + min(groups)) <= short_launches <= 40 * (singles + max(groups)):
            raise ValueError("impossible short MMQ launches in HTTP wave")
    if _delta(a, b, "moe_column_calls", calls) != calls * plan.get("packed", 0):
        raise ValueError("incorrect packed calls in wave")
    _delta(a, b, "moe_ordered_steps", calls)
    bursts = _delta(a, b, "moe_bursts", width)
    if bursts and sum(lengths) <= 1024:
        raise ValueError("burst could not widen this wave")
    launches = _delta(a, b, "layout_calls", 2**63)
    if "layout" in plan and copy and (set(lengths) != {149} or launches < 39 * calls):
        raise ValueError("missing paired layout launches in HTTP wave")
    if "stripe_map" in plan:
        wave_policy.dispatch_delta(a["stripe_calls"], b["stripe_calls"], plan, width)
    before, after = (s.get("admission", {}) for s in (previous, current))
    if ("admission" in previous) != ("admission" in current) or (
            "gather" in plan and (type(after["limit_ms"]) is not int or after["limit_ms"] != plan["gather"])):
        raise ValueError("inconsistent wave admission")
    waits = _delta(before, after, "waits", width)
    joins = _delta(before, after, "joins", min(waits, width // 2))
    if waits and not plan.get("gather"):
        raise ValueError("unexpected waiting in wave")
    return width - prompts, waits - joins


def check(arm, scope, plan):
    result = arm["result"]
    previous = arm["before"]
    enabled = wave_policy.enabled(scope)
    lead_enabled(scope, plan)
    short = short_limit(scope, plan)
    short_mmq = short_mmq_enabled(scope, plan)
    queue = arrival_policy.enabled(scope)
    packet = arrival_policy.packet_dispatch(scope, plan)
    packet_active = False
    late_pair = arrival_policy.late_pair_dispatch(scope, plan)
    late_pair_active = False
    examples = []
    inactive_short_mmq = False
    require_wide_lead = (arrival_policy.native_first(scope, plan)
                         and (plan or {}).get("lead") == 3)
    wide_lead = False
    missed = unmatched_waits = 0
    outstanding = {width for width, stripe in zip(wave_policy.COLUMNS, (plan or {}).get("stripe_map", [0, 0, 0]), strict=True)
                   if stripe}
    for section in ("copy_waves", "quality_waves"):
        for wave in result[section]:
            if ("worker" in wave) != enabled:
                raise ValueError("missing or unexpected HTTP wave reading")
            if not enabled:
                continue
            current = wave["worker"]
            regular = section == "copy_waves"
            unpaired, expired = _wave(previous, current, wave, plan or {}, copy=regular, scope=scope, measured=True)
            if late_pair and regular and len(wave["requests"]) == 4:
                late_pair_active |= current["prefill"]["moe_late_pairs"] > previous["prefill"]["moe_late_pairs"]
            if require_wide_lead and not regular and len(wave["requests"]) == 16:
                wide_lead |= current["prefill"]["moe_leads"] > previous["prefill"]["moe_leads"]
            if short_mmq and not regular:
                inactive_short_mmq |= current["prefill"]["short_mmq_calls"] == previous["prefill"]["short_mmq_calls"]
            if queue:
                arrival_watch.snapshot(current, scope, plan or {}, current["requests"]["completed"])
                example = arrival_watch.wave(previous, current, plan or {}, len(wave["requests"]), unpaired,
                                             elapsed_s=wave["elapsed_s"], scope=scope)
                if packet:
                    packet_active |= _packet_wave(previous, current, wave["requests"], copy=regular)
                if regular and example is not None:
                    examples.append(example)
            elif "arrivals" in current:
                raise ValueError("unassigned FIFO telemetry")
            if regular:
                if len({r["prompt_tokens"] for r in wave["requests"]}) != 1:
                    raise ValueError("inconsistent copy prompts in wave")
                width = wave["width"]
                if width in outstanding and (
                        current["prefill"]["stripe_calls"][width] > previous["prefill"]["stripe_calls"][width]):
                    outstanding.remove(width)
                missed += unpaired
                unmatched_waits += expired
            previous = current
    if outstanding:
        raise ValueError("missing striped dispatch at its own HTTP load")
    if enabled and encode(previous) != encode(arm["after"]):
        raise ValueError("wave measurements do not end at worker snapshot")
    # Copy waves cannot raise either counter. Check each arm separately, even
    # when a prior short-prefill winner supplies a control in a later trial.
    if short and not any(previous["prefill"][key] > arm["before"]["prefill"][key] for key in SHORT_FIELDS):
        raise ValueError("inactive mixed prefill dispatch")
    if (queue and scope["runtime"]["arrival_policy"] == arrival_policy.DRAIN
            and arm.get("name") == "B" and (plan or {}).get("burst") == 1
            and previous["arrivals"]["drain_checks"] <= arm["before"]["arrivals"]["drain_checks"]):
        raise ValueError("inactive FIFO dispatch check")
    if queue and (plan or {}).get("gather_map"):
        observed = {r[0] for r in examples if r[1]}
        if any(limit and depth not in observed for depth, limit in zip(
                arrival_policy.DEPTHS, plan["gather_map"], strict=True)):
            raise ValueError("unexercised learned FIFO depth")
    return {"missed": missed, "unmatched_waits": unmatched_waits,
            **({"late_pair_active": late_pair_active} if late_pair else {}),
            **({"packet_active": packet_active} if packet else {}),
            **({"inactive_wide_lead": not wide_lead} if require_wide_lead else {}),
            **({"inactive_short_mmq": inactive_short_mmq} if short_mmq else {}),
            **({"arrivals": examples} if queue else {})}
