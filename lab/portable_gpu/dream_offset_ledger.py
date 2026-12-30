"""One partition for the engine, one path per client.

Accounting operates on already checked receipts. A native interval can
belong to two clients. Its contribution to wave time is always counted
once. Clock time and CPU charge are different measures.
"""

from collections import Counter

from . import dream_offset_check as audit
from .dream_match import need

BUCKETS = ("prefill", "decode", "wrapper", "instrument", "callback", "other")
PATH = ("own_prefill", "other_prefill", "own_decode", "other_decode", *BUCKETS[2:])


def _partition(record, measured):
    order = record["order"]
    spans = []
    for call in record["calls"]:
        begin, a, b, _, end = call["marks"]
        x, y, _, _ = call["window"]
        owner = tuple(order[i] for i in call["slots"])
        phase = "prefill" if call["prefill"] else "decode"
        spans.extend(
            (
                (begin, a, "instrument", ()),
                (a, x, "wrapper", ()),
                (x, y, phase, owner),
                (y, b, "wrapper", ()),
                (b, end, "instrument", ()),
            )
        )
    spans.extend(
        (entry[0], x, "callback", ())
        for entry, x in zip(record["polls"], record["returns"], strict=True)
    )
    start, end = record["run"]
    prev = start
    total = Counter(dict.fromkeys(BUCKETS, 0))
    partition = []
    for a, b, key, owner in sorted(k for k in spans if k[0] != k[1]):
        need(prev <= a < b <= end, "overlapping wall spans")
        if prev < a:
            partition.append((prev, a, "other", ()))
            total["other"] += a - prev
        partition.append((a, b, key, owner))
        total[key] += b - a
        prev = b
    if prev < end:
        total["other"] += end - prev
        partition.append((prev, end, "other", ()))
    ledger = measured["work"]
    need(
        sum(total.values()) == end - start
        and total["callback"] + total["other"] == ledger["outer"]
        and total["instrument"] == ledger["checks"]
        and total["prefill"] + total["decode"] == ledger["native"]
        and ledger["native"] + total["wrapper"] == ledger["prefill"] + ledger["decode"],
        "disjoint elapsed time",
    )
    return dict(total), partition


def _path(spans, i, lo, hi):
    pieces = Counter(dict.fromkeys(PATH, 0))
    for a, b, key, owner in spans:
        if owner:
            key = ("own_" if i in owner else "other_") + key
        pieces[key] += max(0, min(b, hi) - max(a, lo))
    need(hi >= lo and sum(pieces.values()) == hi - lo, "lost path time")
    return dict(pieces)


def account(row, sizes, initial, lag, grouped):
    checked = audit.measure(row, sizes, initial, lag, grouped)
    wall, spans = _partition(row, checked)
    clients = []
    for i, parts in enumerate(checked["first_parts"]):
        ready = row["arrivals"][i]
        admit = checked["admission"][i]
        first = row["first"][i]
        end = row["finish"][i]
        enter = admit + parts[1]
        earlier = _path(spans, i, ready, admit)
        queued = _path(spans, i, admit, enter)
        before = _path(spans, i, ready, first)
        continuation = _path(spans, i, first, end)
        need(
            before["own_prefill"] == parts[3] > 0
            and continuation["own_decode"] > 0
            and before["own_decode"] == continuation["own_prefill"] == 0
            and before["other_prefill"]
            == earlier["other_prefill"] + queued["other_prefill"]
            and before["other_decode"]
            == earlier["other_decode"] + queued["other_decode"]
            and not earlier["own_prefill"]
            and not queued["own_prefill"]
            and sum(before.values()) == checked["ns"][f"first{i}"]
            and sum(continuation.values()) + sum(before.values())
            == checked["ns"][f"finish{i}"],
            "wrong ownership",
        )
        clients.append(
            {
                "size": sizes[i],
                "late": i >= initial,
                "wait_ns": admit - ready,
                "until_prefill_ns": enter - ready,
                "admitted_until_call_ns": enter - admit,
                "native_until_admission_ns": earlier["other_prefill"]
                + earlier["other_decode"],
                "native_in_queue_ns": queued["other_prefill"] + queued["other_decode"],
                "first": before,
                "remaining": continuation,
            }
        )
    return {
        "wall": wall,
        "process_cpu": checked["cpu"],
        "caller_cpu_in_native": checked["work"]["thread"],
        "clients": clients,
        "metrics": checked["ns"],
        "packets": checked["packets"],
    }
