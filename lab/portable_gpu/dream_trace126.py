"""One synchronized trace per wave, each fused launch followed by its own witness."""

import re
from bisect import bisect_right

from ironmule._experience_store import encode, sha

from . import dream_bind126 as wire
from .dream_match import need

kernel = wire.routes.kernel_profile
MARK = "ironmule.route126."
RUNTIME = re.compile(r"cudaLaunchKernel(?:ExC)?(?:_ptsz)?(?:_v[0-9]+)?")
PROBE = re.compile(r"void im125_snapshot<([0-9]+)>\(")


def natural(x, positive=False):
    need(type(x) is int and int(positive) <= x < 2**63, "invalid trace integer")
    return x


def calls(ref):
    result = []
    decodes = 0
    for shape in ref["full_shapes"]:
        if decodes == kernel.DECODE_STEPS:
            need(not shape["prompt"], "late prompt")
            continue
        need(not (shape["decode"] and shape["prompt"]), "mixed phase")
        result.append(shape)
        decodes += int(not shape["prompt"])
    return result


def marker(scope, label, i, ref):
    if ref["full_shapes"][i]["prompt"]:
        key = wire.ticket(scope, label, i, ref)
    else:
        key = sha(encode(["decode", scope, label, i]))
    return f"{MARK}{i}.{key}"


def special(name):
    return "im125_snapshot" in name or "mul_mat_q<(ggml_type)12," in name


def project(events):
    """Strip unneeded profiler fields without losing launch correlation or other kernels."""
    need(type(events) is list and 0 < len(events) <= 2_000_000, "trace extent")
    kernels = []
    spans = {}
    hosts = {}
    wanted = set()
    for e in events:
        category = e.get("cat")
        name = e.get("name", "")
        if category in ("cuda_runtime", "cuda_driver"):
            need("graphlaunch" not in name.lower(), "graph replay")
        if e.get("ph") != "X":
            continue
        if category == "user_annotation" and name.startswith(MARK):
            need(name not in spans, "duplicate marker")
            spans[name] = [kernel._ns(e["ts"]), kernel._ns(e["dur"])]
        elif category == "cuda_runtime" and RUNTIME.fullmatch(name):
            c = natural(e["args"]["correlation"], True)
            need(c not in hosts, "duplicate host correlation")
            hosts[c] = [c, kernel._ns(e["ts"]), kernel._ns(e["dur"]), natural(e["tid"])]
        elif category == "kernel":
            args = e["args"]
            need(natural(args["device"]) == 0, "foreign device")
            c = natural(args["correlation"], True)
            row = [
                kernel._ns(e["ts"]),
                kernel._ns(e["dur"]),
                c,
                natural(args["context"]),
                natural(args["stream"]),
            ]
            if special(name):
                need(len(name) <= 8192 and name.isprintable(), "invalid symbol")
                row.extend([name, args["grid"], args["block"]])
                wanted.add(c)
            kernels.append(row)
    need(wanted <= hosts.keys(), "missing runtime launch")
    return {
        "spans": spans,
        "kernels": sorted(kernels),
        "runtime": [hosts[c] for c in sorted(wanted)],
    }


def _windows(trace, ref, scope, label):
    shapes = calls(ref)
    spans = trace["spans"]
    names = [marker(scope, label, i, ref) for i in range(len(shapes))]
    need(set(spans) == set(names), "unbound or incomplete marker")
    starts = []
    batches = []
    last = 0
    for name in names:
        start, length = spans[name]
        need(natural(start) >= last and natural(length, True), "overlapping marker")
        last = start + length
        starts.append(start)
        batches.append((start, last, []))
    seen = set()
    last = 0
    for row in trace["kernels"]:
        need(len(row) in (5, 8), "bad kernel record")
        start, length, c, ctx, stream = row[:5]
        need(
            natural(start) >= last and natural(length, True),
            "unordered or empty kernel",
        )
        last = start
        need(
            natural(c, True) not in seen and natural(ctx) >= 0 and natural(stream) >= 0,
            "duplicate kernel correlation",
        )
        seen.add(c)
        i = bisect_right(starts, start) - 1
        if i < 0 or start >= batches[i][1]:
            need(len(row) == 5, "unmarked target")
            need(
                i + 1 == len(starts) or start + length <= starts[i + 1],
                "kernel crosses into marker",
            )
            continue
        need(start + length <= batches[i][1], "kernel crosses out of marker")
        batches[i][2].append(row)
    return batches


def _pair(row, seq, n, width, hosts, left, right, previous):
    start, _duration, c, ctx, stream, symbol, grid, block = row
    slot, probe = divmod(seq, 2)
    if probe:
        match = PROBE.match(symbol)
        need(
            match
            and match[1] == str(slot)
            and encode([grid, block]) == encode([[32, 1, 1], [128, 1, 1]]),
            "wrong witness",
        )
    else:
        sig = f"void mul_mat_q<(ggml_type)12, {width}, false, (ggml_prec)30, true, false>("
        expected = [[256 + (8 * n + width - 1) // width, 8, 1], [32, 8, 1]]
        need(
            symbol.startswith(sig) and encode([grid, block]) == encode(expected),
            "wrong MMQ specialization",
        )
    need(c in hosts, "unbound kernel")
    begin, length, tid = hosts.pop(c)
    need(left <= begin <= start and begin + length <= right, "launch outside marker")
    if previous:
        need(
            previous[0] == (ctx, stream, tid) and previous[1] <= begin,
            "wrong stream or enqueue order",
        )
    return ((ctx, stream, tid), begin + length)


def join(trace, raw, ref, scope, label):
    """No clock is transferable to graph serving. Return private per-call evidence only."""
    need(
        type(raw) is bytes and set(trace) == {"kernels", "spans", "runtime"},
        "trace schema",
    )
    windows = _windows(trace, ref, scope, label)
    hosts = {}
    for c, ts, d, tid in trace["runtime"]:
        need(natural(c, True) not in hosts, "duplicate launch")
        hosts[c] = (natural(ts), natural(d, True), natural(tid))
    offset = 0
    result = []
    track = None
    for i, (start, end, events) in enumerate(windows):
        shape = ref["full_shapes"][i]
        need(events, "empty marker")
        n = shape["prompt"]
        if not n:
            # V77 has 40 Q4_K calls in each of six 16-token decode markers.
            # Check those launches separately. They never own an observer packet.
            launches = [v for v in events if len(v) == 8]
            need(
                len(launches) == (40 if shape["decode"] == 16 else 0),
                "unexpected decode launches",
            )
            previous = None
            for row in launches:
                previous = _pair(row, 0, 16, 8, hosts, start, end, previous)
                need(track == previous[0][:2], "foreign decode stream")
            continue
        width = ref["width"]
        key = wire.ticket(scope, label, i, ref)
        extent = 4 * wire.LAYERS * wire.words(n, width)
        routes = wire.unpack(raw[offset : offset + extent], n, width, key)
        offset += extent
        seq = 0
        last = start
        previous = None
        other = 0
        for row in events:
            begin, duration, c = row[:3]
            need(begin >= last, "overlapping prefill activity")
            last = begin + duration
            if len(row) == 5:
                need(seq % 2 == 0, "interleaved kernel")
                other += duration
                continue
            need(seq < 2 * wire.LAYERS, "excess launches")
            previous = _pair(row, seq, n, width, hosts, start, end, previous)
            this = previous[0][:2]
            need(track is None or track == this, "stream changed across markers")
            track = this
            route = routes[seq // 2]
            name = "witness" if seq % 2 else "matrix"
            route[name] = {"correlation": c, "at_ns": begin - start, "ns": duration}
            seq += 1
        need(seq == 2 * wire.LAYERS, "partial submission")
        matrix = sum(r["matrix"]["ns"] for r in routes)
        probe = sum(r["witness"]["ns"] for r in routes)
        result.append(
            {
                "index": i,
                "shape": shape,
                "ticket": key,
                "slots": routes,
                "matrix_ns": matrix,
                "observer_ns": probe,
                "other_kernel_ns": other,
                "unassigned_ns": end - start - matrix - probe - other,
                "span_ns": end - start,
            }
        )
    need(result and offset == len(raw) and not hosts, "unassigned record or launch")
    return result
