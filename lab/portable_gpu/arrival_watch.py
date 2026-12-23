"""Reconstruct each FIFO decision from the service's bounded trace."""
from __future__ import annotations

import math

from ironmule import arrival_policy
from ironmule._experience_store import encode
from ironmule_product.types import MAX_OUTPUT_TOKENS

_FIELDS = {"depth", "capacity", "limit_ms", "waited_us", "joined", "streamed", "first_us"}
_DRAIN = {"scan_us", "drain_us", "drained", "drain_gaps_us"}
_TOTALS = {"drain_checks", "drained"}


def _wake_enabled(scope, plan, *states):
    """The trial scope is shared by all three arms. Only B gets its strategy."""
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict):
        return False
    receipt = runtime.get("profile_mmq")
    if "fifo_wake" not in runtime:
        if "wake_costs" in runtime or type(receipt) is dict and receipt.get("version") == "j8-j16-wake-v1":
            raise ValueError("missing FIFO wake protocol")
        return False
    from ironmule import evolution

    from . import profile_watch

    conflicts = {"stream_dispatch", "dual_dispatch", "prefill_rendezvous", "parity_dispatch",
                 "partial_dispatch", "early_dispatch", "packet_dispatch", "late_pair_dispatch",
                 "stagger_prefix", "tail_dispatch", "cold_handoff", "mixed_cuda"}
    if (runtime["fifo_wake"] != profile_watch.FIFO_WAKE or runtime.get("arrival_policy") != arrival_policy.DRAIN
            or runtime.get("short_wave") != profile_watch.SHORT_WAVE or conflicts.intersection(runtime)
            or type(receipt) is not dict or type(runtime.get("profile_pair")) is not dict
            or type(scope.get("hardware")) is not dict):
        raise ValueError("unbound FIFO wake protocol")
    assigned = profile_watch.assigned(scope)  # includes the two fresh panel receipts
    if plan:
        if not assigned or encode(plan) != encode(scope["strategy"]):
            raise ValueError("unassigned FIFO wake strategy")
        evolution.validate(plan)
        if plan["gather"] or plan["ordered"]:
            raise ValueError("ineligible FIFO wake strategy")
    for state in states:
        if "strategy" in state and encode(state["strategy"]) != encode(plan or None):
            raise ValueError("FIFO wake worker strategy changed")
        if "admission" in state:
            admission = state["admission"]
            if (type(admission) is not dict or any(type(admission.get(k)) is not int or admission[k]
                                                  for k in ("limit_ms", "waits", "joins"))):
                raise ValueError("paid admission in FIFO wake trial")
    return bool(plan)


def _wake(row, prefix):
    """A wake receipt counts only FIFO writes completed before the first frame."""
    marker = row["wake"]
    if row["joined"] or row["limit_ms"] or row["waited_us"]:
        raise ValueError("unexpected paid FIFO wake")
    if prefix == row["capacity"]:
        if marker is not None:
            raise ValueError("FIFO wake after full dispatch")
        return
    if (type(marker) is not dict or set(marker) != {"sent_us", "frame_us", "joins"}
            or type(marker["sent_us"]) is not int or type(marker["frame_us"]) is not int
            or type(marker["joins"]) is not list or len(marker["joins"]) > row["streamed"]):
        raise ValueError("malformed FIFO wake evidence")
    last, frame = marker["sent_us"], marker["frame_us"]
    if not (row["drain_us"] or 0) <= last <= frame < 2**53:
        raise ValueError("inconsistent FIFO wake command timing")
    sent = 0
    for entry in marker["joins"]:
        if (type(entry) is not list or len(entry) != 2 or any(type(v) is not int for v in entry)
                or not max(last, row["first_us"]) <= entry[0] <= frame
                or not 1 <= entry[1] <= row["streamed"] - sent):
            raise ValueError("invalid FIFO wake stream write")
        last = entry[0]
        sent += entry[1]


def _direct(row, plan):
    """Reconstruct the only permitted second check from the original FIFO depth."""
    n, paid, limit = row["depth"], row["joined"], row["limit_ms"]
    scan, end, extra, gaps = (row[k] for k in ("scan_us", "drain_us", "drained", "drain_gaps_us"))
    expected = plan.get("burst") == 1 and n + paid < 16 and (not limit or paid == 1)
    if (type(extra) is not int or not 0 <= extra <= 16 - n - paid
            or type(gaps) is not list or len(gaps) != extra):
        raise ValueError("invalid FIFO drain coverage")
    if not expected:
        if scan is not None or end is not None or extra:
            raise ValueError("unexpected FIFO dispatch check")
        return 0
    if (type(scan) is not int or type(end) is not int or not row["waited_us"] <= scan <= end < 2**53
            or any(type(gap) is not int or not 0 <= gap <= scan for gap in gaps)
            or gaps != sorted(gaps) or paid and extra and end > 1000*limit):
        raise ValueError("invalid FIFO dispatch timing")
    if extra and (type(row["first_us"]) is not int or (
            row["first_us"] > gaps[0] if paid else row["first_us"] != gaps[0])):
        raise ValueError("inconsistent FIFO partner and dispatch order")
    return extra


def _dispatch(row, prefix, *, dual=False):
    info = row["dispatch"]
    fields = {"batch_us", "sent_us", "ready_us", "frame_us", "consumers"}
    if dual:
        fields.add("second_us")
    if (type(info) is not dict or set(info) != fields
            or any(type(v) is not int or not 0 <= v < 2**53 for v in info.values())):
        raise ValueError("invalid dispatch timing")
    batch, sent = info["batch_us"], info["sent_us"]
    if (not row["waited_us"] <= batch <= sent <= info["ready_us"] <= info["frame_us"]
            or info["consumers"] != prefix
            or row["scan_us"] is not None and not batch <= row["scan_us"] <= row["drain_us"] <= sent):
        raise ValueError("inconsistent dispatch timeline")
    if dual:
        second = info["second_us"]
        valid_second = second == 0 if prefix + row["streamed"] < 2 else second >= max(1, info["frame_us"])
        if not valid_second:
            raise ValueError("inconsistent second request timeline")


def _partial(row, threshold):
    """Reconcile the suffix at the locked scan with actual joins after any handback."""
    if row["joined"] or row["limit_ms"] or row["waited_us"]:
        raise ValueError("unexpected timed gather during partial stream trial")
    marker = row["partial"]
    if marker is None:
        # Enqueue and scan share the service lock. With an empty drain and
        # no held suffix, any stream joiner must have arrived after the check.
        # A refused FIFO suffix prohibits joins in this command altogether.
        if row["streamed"] and not row["drained"] and row["first_us"] < row["drain_us"]:
            raise ValueError("unaccounted FIFO suffix before dispatch")
        return
    fields = {"width", "gaps_us", "matched", "max_tokens"}
    if (type(marker) is not dict or set(marker) != fields
            or any(type(marker[k]) is not int for k in fields - {"gaps_us"})
            or type(marker["gaps_us"]) is not list):
        raise ValueError("malformed partial stream evidence")
    depth, width, gaps = row["depth"], marker["width"], marker["gaps_us"]
    if (not 1 <= depth <= 3 or not threshold <= width < row["capacity"]
            or not 1 <= marker["max_tokens"] <= 64
            or not width - depth == len(gaps) == marker["matched"] <= row["streamed"]
            or row["dispatch"]["consumers"] != depth or row["drained"] or row["drain_gaps_us"]):
        raise ValueError("invalid partial stream coverage")
    if (any(type(gap) is not int or not 0 <= gap <= row["scan_us"] for gap in gaps)
            or gaps != sorted(gaps) or gaps[0] != row["first_us"]):
        raise ValueError("inconsistent partial stream timing")


def _early(row, *, packet=False):
    """Reconstruct the first write of the suffix and match it to streams actually served."""
    marker, held = row["early"], row["partial"]
    if marker is None:
        if held is not None:
            raise ValueError("held FIFO suffix missing early stream write")
        return
    fields = {"at_us", "sent", "matched", "gaps_us", "max_tokens"}
    if packet:
        fields.add("coalesced")
    if (type(marker) is not dict or set(marker) != fields
            or any(type(marker[k]) is not int for k in fields - {"gaps_us"})
            or type(marker["gaps_us"]) is not list):
        raise ValueError("malformed early stream evidence")
    dispatch = row["dispatch"]
    gaps, at, limit = marker["gaps_us"], marker["at_us"], marker["max_tokens"]
    if (not 0 < marker["sent"] == marker["matched"] == len(gaps) <= row["streamed"]
            or dispatch["consumers"] + row["streamed"] > row["capacity"]):
        raise ValueError("invalid early stream coverage")
    if (not dispatch["sent_us"] <= at <= dispatch["ready_us"]
            or any(type(gap) is not int or not 0 <= gap <= at for gap in gaps)
            or gaps != sorted(gaps) or not row["drained"] and gaps[0] != row["first_us"]):
        raise ValueError("inconsistent early stream timing")
    # The locked drain precedes every new enqueue. Only the exact held
    # prefix may have earlier timestamps, including an even initial depth.
    prefix = 0
    if held is not None:
        prefix = held["matched"]
        if (gaps[:prefix] != held["gaps_us"] or not held["max_tokens"] <= limit <= 64
                or len(gaps) == prefix and limit != held["max_tokens"]):
            raise ValueError("early write differs from the held FIFO suffix")
    elif not dispatch["consumers"] % 2 or not 64 < limit <= MAX_OUTPUT_TOKENS:
        raise ValueError("ineligible early stream group")
    if len(gaps) > prefix and gaps[prefix] < row["drain_us"]:
        raise ValueError("early joiner predates the completed drain")
    if packet:
        # Both full and incomplete held suffixes were captured before the
        # command. The long-copy poll still happens after that first write.
        full = held is not None and dispatch["consumers"] + marker["sent"] == row["capacity"]
        if (marker["coalesced"] != (marker["sent"] if full else 0)
                or held is not None and gaps[-1] > dispatch["sent_us"]):
            raise ValueError("inconsistent full packet dispatch")


def _event(row, plan, *, drain=False, dispatch=False, dual=False, partial=0, early=False, packet=False, wake=False):
    fields = _FIELDS | _DRAIN if drain else _FIELDS
    if type(wake) is not bool or wake and (not drain or dispatch or plan.get("ordered") or plan.get("gather")
                                           or "gather_map" in plan):
        raise ValueError("unbound FIFO wake evidence")
    if wake:
        fields = fields | {"wake"}
    if type(partial) is not int or partial and (
            not 4 <= partial <= 12 or not dual or plan.get("burst") != 1
            or plan.get("gather") or any(plan.get("gather_map", ()))):
        raise ValueError("unbound partial stream evidence")
    if partial:
        fields = fields | {"partial"}
    if type(early) is not bool or early and not partial:
        raise ValueError("unbound early stream evidence")
    if early:
        fields = fields | {"early"}
    if type(packet) is not bool or packet and not early:
        raise ValueError("unbound full packet dispatch")
    if dual and not dispatch:
        raise ValueError("unbound dual dispatch timeline")
    if dispatch:
        if not drain:
            raise ValueError("unbound dispatch timeline")
        fields = fields | {"dispatch"}
    if (type(row) is not dict or set(row) != fields
            or any(type(row[k]) is not int for k in _FIELDS - {"first_us"})):
        raise ValueError("malformed FIFO observation")
    n, added, late = row["depth"], row["joined"], row["streamed"]
    limit, delay, gap = row["limit_ms"], row["waited_us"], row["first_us"]
    if (row["capacity"] != 16 or not 1 <= n <= 16 or added not in (0, 1)
            or not 0 <= late <= 16-n-added):
        raise ValueError("invalid FIFO coverage")
    # Reconstruct the choice independently of the serving helper. Do not
    # use the number of requests in the completed wave to look up the wait.
    expected = 0
    if n % 2 and n < 16:
        expected = plan["gather_map"][(n-1)//2] if "gather_map" in plan else plan.get("gather", 0)
    if (limit != expected or not 0 <= delay < 2**53 or bool(limit) != bool(delay)
            or added and delay > 1000*limit):
        raise ValueError("wrong FIFO wait or accepted late partner")
    direct = _direct(row, plan) if drain else 0
    if dispatch:
        _dispatch(row, n + added + (direct if dual else 0), dual=dual)
    if n + added + direct + late > 16:
        raise ValueError("FIFO dispatch exceeds capacity")
    if added or direct or late:
        if (type(gap) is not int or not 0 <= gap < 2**53 or added and gap > delay):
            raise ValueError("invalid FIFO submission interval")
    elif gap is not None:
        raise ValueError("arrival without an additional request")
    if partial:
        _partial(row, partial)
    if early:
        _early(row, packet=packet)
    if wake:
        _wake(row, n + direct)
    return n + added + direct + late


def _totals(trace, rows):
    values = [trace[k] for k in ("drain_checks", "drained")]
    if any(type(n) is not int or not 0 <= n < 2**53 for n in values):
        raise ValueError("invalid FIFO dispatch counters")
    return (values[0] - sum(r["scan_us"] is not None for r in rows),
            values[1] - sum(r["drained"] for r in rows))


def snapshot(state, scope, plan, count):
    active = arrival_policy.enabled(scope)
    wake = _wake_enabled(scope, plan, state)
    partial = arrival_policy.partial_threshold(scope, plan)
    if active != ("arrivals" in state) or "gather_map" in plan and not active:
        raise ValueError("unexpected or missing FIFO evidence")
    if not active:
        return
    if "layout" in plan and "gather_map" not in plan:
        raise ValueError("missing local queue decision")
    trace = state["arrivals"]
    drain = scope["runtime"]["arrival_policy"] == arrival_policy.DRAIN
    fields = {"groups", "covered", "events", "version"}
    if drain:
        fields.update(_TOTALS)
    if (type(trace) is not dict or set(trace) != fields
            or trace["version"] != scope["runtime"]["arrival_policy"] or type(trace["groups"]) is not int
            or type(trace["covered"]) is not int or trace["covered"] != count
            or not 0 <= trace["groups"] <= count or type(trace["events"]) is not list
            or len(trace["events"]) != min(16, trace["groups"])):
        raise ValueError("invalid FIFO snapshot")
    events = trace["events"]
    earlier = trace["groups"] - len(events)
    dispatch = arrival_policy.native_first(scope, plan)
    dual = arrival_policy.dual_dispatch(scope, plan)
    early = arrival_policy.early_dispatch(scope, plan)
    packet = arrival_policy.packet_dispatch(scope, plan)
    left = count - sum(_event(row, plan, drain=drain, dispatch=dispatch, dual=dual, partial=partial,
                              early=early, packet=packet, wake=wake) for row in events)
    if not earlier <= left <= 16 * earlier:
        raise ValueError("invalid FIFO group size")
    waits = sum(row["limit_ms"] > 0 for row in events)
    joins = sum(row["joined"] for row in events)
    admission = state.get("admission", {})
    before = [admission.get("waits", 0) - waits, admission.get("joins", 0) - joins]
    if not 0 <= before[1] <= before[0] <= earlier:
        raise ValueError("FIFO history and admission counters disagree")
    if drain:
        checks, extra = _totals(trace, events)
        if (not 0 <= checks <= earlier or checks and not plan.get("burst")
                or not 0 <= extra <= min(15 * checks, left - earlier - before[1])):
            raise ValueError("FIFO history and dispatch counters disagree")


def _groups(sizes, prompts, triples, quads=0):
    """No prefill call can consume requests from two different scheduler groups."""
    # For each feasible combination of wider calls, retain the largest remaining pair capacity.
    capacity = {(0, 0): 0}
    for n in sizes:
        possible = {}
        for (used_t, used_q), pairs in capacity.items():
            for q in range(min(n // 4, quads - used_q) + 1):
                for t in range(min((n - 4*q) // 3, triples - used_t) + 1):
                    key = (used_t + t, used_q + q)
                    possible[key] = max(possible.get(key, 0), pairs + (n - 4*q - 3*t)//2)
        capacity = possible
    rest = prompts - 3*triples - 4*quads
    if rest < 0 or rest % 2 or capacity.get((triples, quads), -1) < rest // 2:
        raise ValueError("FIFO groups cannot supply the reported prefill calls")


def full_packet(rows):
    """Only call after validating the newly served packet-mode FIFO events."""
    return any(row["early"] and row["early"]["coalesced"] for row in rows)


def wave(previous, current, plan, width, missed, *, elapsed_s, scope=None):
    a, b = previous["arrivals"], current["arrivals"]
    count = b["groups"] - a["groups"]
    if not 1 <= count <= width <= 16 or b["covered"] - a["covered"] != width:
        raise ValueError("FIFO wave coverage mismatch")
    rows = b["events"][-count:]
    if encode((a["events"] + rows)[-16:]) != encode(b["events"]):
        raise ValueError("FIFO observation changed after dispatch")
    if a["version"] != b["version"]:
        raise ValueError("FIFO version changed")
    drain = b["version"] == arrival_policy.DRAIN
    wake = _wake_enabled(scope or {}, plan, previous, current)
    dispatch = arrival_policy.native_first(scope or {}, plan)
    dual = arrival_policy.dual_dispatch(scope or {}, plan)
    partial = arrival_policy.partial_threshold(scope or {}, plan)
    early = arrival_policy.early_dispatch(scope or {}, plan)
    packet = arrival_policy.packet_dispatch(scope or {}, plan)
    sizes = [_event(row, plan, drain=drain, dispatch=dispatch, dual=dual, partial=partial,
                    early=early, packet=packet, wake=wake) for row in rows]
    if drain and _totals(b, rows) != _totals(a, []):
        raise ValueError("wrong per-wave FIFO dispatch counts")
    if len(sizes) != count or sum(sizes) != width:
        raise ValueError("FIFO wave and request counts differ")

    def delta(field):
        x, y = ((state.get("prefill") or {}).get(field, 0) for state in (previous, current))
        if type(x) is not int or type(y) is not int or not 0 <= x <= y < 2**63:
            raise ValueError("invalid FIFO prefill counter")
        return y - x

    triples = delta("moe_triples") + delta("moe_short_triples")
    quads = delta("moe_short_quads")
    # FIFO-only replay (including advice import) must also reject a split
    # command. The worker replay separately proves the row lengths.
    if packet and full_packet(rows) and (
            sizes != [16] or type(missed) is not int or missed != 4 or triples or quads
            or delta("calls") != 6 or delta("prompts") != 12 or delta("moe_bin_moves")):
        raise ValueError("invalid full packet prefill coverage")
    _groups(sizes, width - missed, triples, quads)
    # This scheduler is single-threaded. Its waits are disjoint, inside the
    # HTTP barrier and rounded up individually to whole microseconds.
    if type(elapsed_s) not in (int, float) or not math.isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError("invalid FIFO wave duration")
    span = math.ceil(elapsed_s * 1e6)
    if wake:
        # Groups cannot overlap. A frame includes any preceding FIFO drain.
        # A regular poll may still admit a later request after that frame.
        ends = [max(r["wake"]["frame_us"] if r["wake"] else r["drain_us"] or 0,
                    r["first_us"] or 0) for r in rows]
        if any(end > span for end in ends) or sum(ends) > span + len(rows) - 1:
            raise ValueError("FIFO wake timeline exceeds the HTTP wave")
    if dispatch:
        timelines = [row["dispatch"] for row in rows]
        if dual and any(timing["second_us"] > span for timing in timelines):
            raise ValueError("second request timeline exceeds the HTTP wave")
        if sum(max(timing["frame_us"], timing.get("second_us", 0))
               for timing in timelines) > span + len(rows) - 1:
            raise ValueError("dispatch timeline exceeds the HTTP wave")
    # Dispatch decisions already include the partner wait. Count it only once.
    waits = [r.get("drain_us") or r["waited_us"] for r in rows if r["limit_ms"] or r.get("drain_us")]
    if (sum(waits) > span + max(0, len(waits)-1)
            or any((r["first_us"] or 0) > span for r in rows)):
        raise ValueError("FIFO timing exceeds the HTTP wave")
    for name, total in (("waits", sum(r["limit_ms"] > 0 for r in rows)),
                        ("joins", sum(r["joined"] for r in rows))):
        if current.get("admission", {}).get(name, 0) - previous.get("admission", {}).get(name, 0) != total:
            raise ValueError("wrong per-wave FIFO admission counts")
    # Only a single scheduler group can be attributed the whole wave's
    # prefill result. Multiple groups remain checked but cannot teach a wait.
    if len(rows) == 1 and rows[0]["depth"] % 2 and not plan.get("triple") and width % 2 == 0:
        r = rows[0]
        # A partner already in the initial command at no wait cannot teach
        # a paid wait, even if a different pair later missed grouped prefill.
        if r.get("partial") is not None or r.get("drained") and not r["joined"]:
            return None
        return [r["depth"], r["limit_ms"], r["first_us"], r["joined"], missed]
    return None
