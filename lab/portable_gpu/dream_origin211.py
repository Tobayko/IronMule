"""Loss-aware projection of one-shot V210 diagnostic receipts.

No GPU attestation. The controller must bind the full wire bytes and raw V207
series independently of this reader. Marker tags on the SDK are 64 bits.
Never manufacture driver IDs, invent missing launch edges or repair symbols.
"""

import json
from dataclasses import replace

from ironmule._experience_store import encode, sha

from . import dream_observe207 as observer
from .dream_match import need

reader = observer.reader
NAMES = {
    (2, 211): "cudaLaunchKernel",
    (2, 214): "cudaLaunchKernel_ptsz",
    (2, 430): "cudaLaunchKernelExC",
    (2, 431): "cudaLaunchKernelExC_ptsz",
    (1, 307): "cuLaunchKernel",
    (1, 442): "cuLaunchKernel_ptsz",
    (1, 652): "cuLaunchKernelEx",
    (1, 653): "cuLaunchKernelEx_ptsz",
}
SYNC = (2, 165)


def numbers(parts, count):
    need(
        len(parts) == count
        and all(
            0 < len(p) <= 20 and p.isdigit() and (len(p) == 1 or p[0] != 48)
            for p in parts
        ),
        "invalid wire fields",
    )
    result = tuple(map(int, parts))
    need(max(result) < 2**64, "wire overflow")
    return result


def events(raw, key, track):
    need(
        type(raw) is bytes
        and 0 < len(raw) <= 8 << 20
        and raw.endswith(b"\n")
        and observer.frame.valid(key)
        and type(track) is tuple
        and len(track) == 5
        and all(type(i) is int and 0 <= i < 2**32 for i in track)
        and min(track[1], *track[3:]) > 0,
        "missing receipt",
    )
    lines = raw[:-1].split(b"\n")
    need(6 <= len(lines) <= 40000 and lines[0].startswith(b"M "), "record budget")
    tag, left, right, pid, tid, req, ret, reads, issues, drops, count = numbers(
        lines[0][2:].split(b" "), 11
    )
    need(
        tag == int(key[:16], 16) != 0
        and (pid, tid) == track[3:]
        and 0 < left < right <= left + 60_000_000_000,
        "wrong marker",
    )
    need(
        0 < req == ret <= 128
        and reads == ret + 2
        and issues == drops == 0
        and 0 < count <= 3072,
        "incomplete drain",
    )
    api_count, extra = divmod(len(lines) - 1 - count, 4)
    need(extra == 0 and count + 1 <= api_count <= 2 * count + 1, "missing records")
    tags = []
    calls = {}
    callbacks = []
    kernels = {}
    for i, line in enumerate(lines[1:]):
        if i < api_count:
            need(line.startswith(b"E "), "missing external ID")
            c, value = numbers(line[2:].split(b" "), 2)
            need(value == tag and 0 < c < 2**32, "foreign external ID")
            tags.append(c)
        elif i < 2 * api_count:
            need(line.startswith(b"A "), "missing API")
            domain, cb, c, proc, thread, x, y, status = numbers(line[2:].split(b" "), 8)
            need(
                c == tags[i - api_count]
                and (proc, thread) == (pid, tid)
                and status == 0
                and ((domain, cb) in NAMES or (domain, cb) == SYNC)
                and left <= x < y <= right
                and (domain, c) not in calls,
                "foreign or duplicate API",
            )
            calls[domain, c] = (cb, x, y)
        elif i < 4 * api_count:
            need(line.startswith(b"C "), "missing callback")
            domain, cb, c, ctx, site, status = numbers(line[2:].split(b" "), 6)
            need(ctx == track[1] and status == 0 and site in (0, 1), "failed callback")
            callbacks.append((domain, cb, c, site))
        else:
            need(line.startswith(b"K "), "missing kernel")
            fields = line[2:].split(b" ", 12)
            need(
                len(fields) == 13
                and 0 < len(fields[-1]) < 1024
                and all(32 <= v <= 126 for v in fields[-1]),
                "bad symbol",
            )
            c, x, y, device, ctx, stream, *dims = numbers(fields[:-1], 12)
            need(
                0 < c < 2**32
                and c not in kernels
                and (device, ctx, stream) == track[:3]
                and left <= x < y <= right
                and 0 < min(dims) <= max(dims) < 2**31,
                "foreign kernel",
            )
            kernels[c] = (x, y, dims, fields[-1].decode("ascii"))

    def micros(ns):
        # Subtract the integer origin first. Never float-convert an epoch.
        value = ns // 1000 if ns % 1000 == 0 else ns / 1000
        need(reader.date_ns(value) == ns, "unrepresentable timestamp")
        return value

    def event(cat, name, x, y, **other):
        return dict(
            cat=cat,
            name=name,
            ph="X",
            ts=micros(x - left + 10000),
            dur=micros(y - x),
            **other,
        )

    projected = [
        event("user_annotation", reader.PREFIX + key, left, right, pid=pid, tid=tid)
    ]
    expected = []
    last = host = left
    for c, (x, y, dims, symbol) in sorted(kernels.items(), key=lambda item: item[1][0]):
        need((2, c) in calls and last <= x, "missing runtime or overlapping kernels")
        cb, begin, end = calls.pop((2, c))
        need((2, cb) in NAMES and host <= begin <= x, "reordered launch")
        expected.append((2, cb, c, 0))

        def launch(domain, code, start, stop, correlation):
            projected.append(
                event(
                    "cuda_runtime" if domain == 2 else "cuda_driver",
                    NAMES[domain, code],
                    start,
                    stop,
                    pid=pid,
                    tid=tid,
                    args={"correlation": correlation},
                )
            )

        launch(2, cb, begin, end, c)
        if (1, c) in calls:
            driver, a, b = calls.pop((1, c))
            need(begin <= a <= x and a < b <= end, "ambiguous nested API")
            expected.extend([(1, driver, c, 0), (1, driver, c, 1)])
            launch(1, driver, a, b, c)
        expected.append((2, cb, c, 1))
        projected.append(
            event(
                "kernel",
                symbol,
                x,
                y,
                args={
                    "correlation": c,
                    "device": track[0],
                    "context": track[1],
                    "stream": track[2],
                    "grid": dims[:3],
                    "block": dims[3:],
                },
            )
        )
        last, host = y, end
    need(len(calls) == 1, "unmatched or missing API")
    (domain, c), (cb, start, stop) = calls.popitem()
    need(
        (domain, cb) == SYNC and c not in kernels and start >= host and stop >= last,
        "no final synchronization",
    )
    expected.extend([(domain, cb, c, 0), (domain, cb, c, 1)])
    need(expected == callbacks, "callback order or identity")
    # Match the independent V207 fixture ordering. Sync and external tags
    # are kept in the full receipt. Never charge synchronization twice.
    return encode({"traceEvents": projected[::-1]}), {
        "left": left,
        "right": right,
        "wire": sha(raw),
        "tag": tag,
        "kernels": count,
        "api": api_count,
        "callbacks": len(expected),
        "reads": reads,
        "drops": drops,
        "sync": [start, stop],
    }


def seal(original, receipts):
    need(
        observer.frame.valid(original)
        and type(receipts) is tuple
        and len(receipts) == 6
        and all(type(v) is bytes and 0 < len(v) <= 8 << 20 for v in receipts),
        "six full receipts required",
    )
    return sha(encode(["origin211", original, [sha(v) for v in receipts]]))


def verify(
    profile, reference, scope, label, index, inputs, records, oracle, receipts, expected
):
    original = observer.prepare(
        reference, scope, label, index, inputs, records, oracle
    )[0]
    need(
        observer.frame.valid(expected) and expected == seal(original, receipts),
        "foreign native receipt",
    )
    checked = []
    rows = []
    tags = set()
    lower = upper = None
    last = 0
    for rec, wire in zip(records, receipts, strict=True):
        events_in = json.loads(rec.raw, object_pairs_hook=reader.edges.fields)[
            "traceEvents"
        ]
        markers = [e["name"] for e in events_in if e["cat"] == "user_annotation"]
        need(len(markers) == 1 and markers[0].startswith(reader.PREFIX), "wrong marker")
        raw, info = events(wire, markers[0][len(reader.PREFIX) :], scope.track)
        need(
            raw == rec.raw and info["tag"] not in tags and last <= info["left"],
            "disagreement or replay",
        )
        tags.add(info["tag"])
        last = info["right"]
        lo = info["right"] - rec.wall[2]
        hi = info["left"] - rec.wall[1]
        lower = lo if lower is None else max(lower, lo)
        upper = hi if upper is None else min(upper, hi)
        need(lower <= upper, "no common clock offset")
        checked.append(replace(rec, raw=raw))
        rows.append(info)
    report = observer.verify(
        profile,
        reference,
        scope,
        label,
        index,
        inputs,
        tuple(checked),
        oracle,
        original,
    )
    return {
        "passes": rows,
        "receipt": expected,
        "proof": sha(encode(report)),
        "totals": {
            k: sum(item[k] for item in rows)
            for k in ("kernels", "api", "callbacks", "reads", "drops")
        },
        "comparisons": len(report["deltas"]),
        "roles": [v.role for v in checked],
        "clock_range": [lower, upper],
        "device_execution_attested": False,
        "service_qualified": False,
        "event_loss_excluded": False,
        "training_labels": 0,
    }


def replay(profile, reference, data):
    from . import dream_mirror207 as fixture

    need(
        type(data) is bytes and len(data) <= 8 << 20 and data.startswith(b"M "),
        "fixture size",
    )
    packets = tuple(
        b"M " + s + b"\n" for s in data[2:].removesuffix(b"\n").split(b"\nM ")
    )
    need(b"".join(packets) == data and len(packets) == 7, "fixture boundaries")
    tiny, receipts = packets[0], packets[1:]
    _, info = events(tiny, "0000000000000063" + "0" * 48, (0, 1, 7, 11, 7))
    need(info["api"] == 3 and info["kernels"] == 1, "nested driver fixture")
    args = fixture.fixture(profile, reference, fixture.cases.SHAPES[0])
    original = observer.prepare(reference, *args)[0]
    expected = seal(original, receipts)
    result = verify(profile, reference, *args, receipts, expected)
    return {"simulation": True, "nested": info, **result}
