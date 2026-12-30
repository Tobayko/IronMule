"""Diagnostic-only A/B/AA and B/A/AA. Measure the observer without crediting its costs.

A and AA profile the very same loaded image with route capture disarmed.
B enables route capture. No measured or simulated value changes a gate.
"""

import contextlib
import ctypes
import json
import tempfile
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_device127 as device
from . import dream_route130 as guard
from .dream_match import need

wire = device.wire
trace = device.trace
kernel = device.kernel
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
SCHEDULE = sum(ORDERS, ())
METRICS = (
    "wall_ns",
    "setup_ns",
    "inner_ns",
    "finish_ns",
    "span_ns",
    "matrix_ns",
    "other_ns",
    "witness_ns",
    "unassigned_ns",
)


def protocol():
    modules = (
        Path(__file__),
        Path(guard.__file__),
        Path(guard.build.__file__),
        Path(guard.registry.__file__),
    )
    return sha(
        encode([guard.build.INPUTS, {f.name: sha(f.read_bytes()) for f in modules}])
    )


def ticket(scope, label, ref, inputs, step):
    identity = device.evidence.fingerprints(scope, label, ref, inputs)
    return sha(encode(["bias131", protocol(), identity, step, SCHEDULE[step]]))


@contextlib.contextmanager
def region(
    torch,
    lib,
    identity,
    label,
    ref,
    index,
    armed,
    frames,
    wall,
    clock=time.perf_counter_ns,
):
    """Bracket setup and the final D2H copy separately from the CUPTI annotation."""
    name = trace.marker(identity, label, index, ref)
    shape = ref["full_shapes"][index]
    n = shape["prompt"]
    width = ref["width"]
    enabled = armed and bool(n)
    start = clock()
    if enabled:
        key = wire.ticket(identity, label, index, ref)
        count = wire.LAYERS * wire.words(n, width)
        buf = ctypes.create_string_buffer(4 * count)
        nonce = ctypes.create_string_buffer(bytes.fromhex(key), 32)
        need(lib.ironmule125_begin(n, width, nonce) == 1, "busy observer")
    try:
        begin = clock()
        with torch.profiler.record_function(name):
            yield
        end = clock()
    finally:
        if enabled:
            ok = lib.ironmule125_end(buf, count)
    if enabled:
        need(ok == 1, "incomplete observer")
        frames.extend(buf.raw)
    stop = clock()
    wall.append([name, start, begin, end, stop])


def project(events):
    result = trace.project(events)
    # The compact V126 format strips ordinary names. Preserve a second
    # fingerprint of all non-observer kernels, including their geometry.
    by_id = {}
    for e in events:
        if e.get("ph") != "X" or e.get("cat") != "kernel":
            continue
        a = e["args"]
        c = a["correlation"]
        name = e["name"]
        need(
            type(name) is str
            and 0 < len(name) <= 8192
            and name.isprintable()
            and c not in by_id,
            "invalid kernel identity",
        )
        for field in ("grid", "block"):
            need(
                type(a[field]) is list
                and len(a[field]) == 3
                and all(trace.natural(x, True) for x in a[field]),
                "missing kernel geometry",
            )
        by_id[c] = sha(encode([name, a["grid"], a["block"]]))
    return result, [by_id[v[2]] for v in result["kernels"]]


def verify_pass(ref, label, bound, armed, record, packets, after):
    need(
        set(record) == {"observed", "trace", "wall", "inputs", "sequence"}
        and encode(record["observed"]) == encode(ref)
        and all(t["correct"] is True for t in ref["reference"]),
        "changed output or phase",
    )
    data = record["trace"]
    need(
        set(data) == {"spans", "runtime", "kernels"} and type(packets) is bytes,
        "pass structure",
    )
    windows = trace._windows(data, ref, bound, label)
    need(len(record["wall"]) == len(windows), "incomplete host coverage")
    signatures = {}
    for row, h in zip(data["kernels"], record["sequence"], strict=True):
        need(type(h) is str and wire.DIGEST.fullmatch(h), "kernel fingerprint")
        if len(row) == 8:
            need(sha(encode(row[5:])) == h, "kernel name or geometry changed")
        signatures[row[2]] = h
    if armed:
        guard.layout(packets, ref)
        routes = {v["index"]: v for v in trace.join(data, packets, ref, bound, label)}
    else:
        need(not packets, "control wrote routes")
        routes = {}
    hosts = {}
    for c, ts, d, tid in data["runtime"]:
        need(trace.natural(c, True) not in hosts, "duplicate host launch")
        hosts[c] = (trace.natural(ts), trace.natural(d, True), trace.natural(tid))
    result = []
    track = None
    for i, ((left, right, events), times) in enumerate(
        zip(windows, record["wall"], strict=True)
    ):
        name, start, begin, end, stop = times
        need(
            name == trace.marker(bound, label, i, ref)
            and events
            and after
            <= trace.natural(start, True)
            <= trace.natural(begin)
            < trace.natural(end)
            <= trace.natural(stop)
            and end - begin >= right - left,
            "host sequence",
        )
        after = stop
        f = ref["full_shapes"][i]
        n = f["prompt"]
        count = 39 if n else 40 if f["decode"] == 16 else 0
        previous = None
        last = left
        seq = matrix = other = witness = 0
        order = []
        for row in events:
            at, duration, c, ctx, stream = row[:5]
            if n:
                need(last <= at, "overlap")
                last = at + duration
            is_observer = len(row) == 8 and trace.PROBE.match(row[5])
            if not is_observer:
                order.append([ctx, stream, signatures[c]])
            if len(row) == 5:
                other += duration
                continue
            need(not is_observer or (armed and n), "control snapshot")
            pair_seq = seq if armed and n else seq * 2
            previous = trace._pair(
                row,
                pair_seq,
                n or 16,
                ref["width"] if n else 8,
                hosts,
                left,
                right,
                previous,
            )
            need(track is None or track == (ctx, stream), "stream changed")
            track = (ctx, stream)
            if is_observer:
                witness += duration
            else:
                matrix += duration
            seq += 1
        need(seq == count * (2 if armed and n else 1), "missing matrix launch")
        row = {"index": i, "execution": sha(encode(order)), "prompt": n}
        if n:
            totals = [
                stop - start,
                begin - start,
                end - begin,
                stop - end,
                right - left,
                matrix,
                other,
                witness,
                right - left - matrix - other - witness,
            ]
            row.update(dict(zip(METRICS, totals, strict=True)))
            if armed:
                need(
                    routes[i]["matrix_ns"] == matrix
                    and routes[i]["observer_ns"] == witness,
                    "inconsistent matrix partition",
                )
                row["routes"] = sha(encode([x["routing"] for x in routes[i]["slots"]]))
        result.append(row)
    need(not hosts and track, "unassigned runtime launches")
    return result, after


def compare(scope, label, ref, inputs, passes):
    """Return all four paired differences. Never subtract observer time as a correction."""
    device.evidence.check_scope(scope)
    timeline = []
    stop = 0
    for i, (role, item) in enumerate(zip(SCHEDULE, passes, strict=True)):
        name, record, raw = item
        need(name == role and record["inputs"] == inputs, "unpaired pass")
        bound = ticket(scope, label, ref, inputs, i)
        rows, stop = verify_pass(ref, label, bound, role == "B", record, raw, stop)
        timeline.append(rows)
    diffs = []
    for group in zip(*timeline, strict=True):
        need(
            len({r["execution"] for r in group}) == 1,
            "different underlying kernel sequence",
        )
        if not group[0]["prompt"]:
            continue
        need(group[1]["routes"] == group[3]["routes"], "unstable expert choices")
        for i, order in enumerate(ORDERS):
            panel = dict(zip(order, group[i * 3 : i * 3 + 3], strict=True))
            for control in ("A", "AA"):
                diffs.append(
                    {
                        "index": group[0]["index"],
                        "order": i,
                        "control": control,
                        "delta_ns": {
                            k: panel["B"][k] - panel[control][k] for k in METRICS
                        },
                    }
                )
    need(diffs, "no matched prompt")
    return {
        "kind": scope["kind"],
        "protocol": protocol(),
        "label": label,
        "passes": timeline,
        "differences": diffs,
        "launch_authorized": False,
        "cause_confirmed": False,
        "performance_evidence": False,
        "serving_authorized": False,
        "graph_transfer": False,
        "next": "pause",
        "max_proposals": 0,
    }


def seal(scope, label, step, record, packets):
    """Digest for the trusted supervisor to retain outside the private pass files."""
    need(
        type(step) is int
        and 0 <= step < len(SCHEDULE)
        and type(record) is bytes
        and 0 < len(record) <= 128 << 20
        and type(packets) is bytes
        and len(packets) <= 64 << 20,
        "pass limits",
    )
    return sha(
        encode(
            [protocol(), scope, label, step, SCHEDULE[step], sha(record), sha(packets)]
        )
    )


def replay(scope, label, reference, inputs, artifacts, pins):
    """Use the independently retained digests and a fresh reference, never embedded claims."""
    device.evidence.check_scope(scope)
    need(
        type(pins) is list and len(pins) == len(set(pins)) == len(SCHEDULE),
        "pass inventory",
    )
    ref = wire.routes._reference(reference)["waves"][label]

    def checked():
        for i, (pair, pin) in enumerate(zip(artifacts, pins, strict=True)):
            record, packets = pair
            need(pin == seal(scope, label, i, record, packets), "wrong sealed pass")
            yield SCHEDULE[i], device.evidence._parse(record), packets

    return compare(scope, label, ref, inputs, checked())


def paired(
    torch,
    lib,
    engine,
    tokenizer,
    tasks,
    split,
    label,
    scope,
    reference,
    path,
    save,
    *,
    model_path,
    library_pin,
):
    """Internal API for a separately authorized private worker. No model or rental startup.

    save(step, role, record, packets) must retain and return each external digest.
    The returned differences are descriptive, never an authorization.
    """
    device.evidence.check_scope(scope)
    need(
        scope["kind"] == "diagnostic" and callable(save),
        "independent supervisor required",
    )
    guard.environment(guard.os.environ)
    from ironmule import ggml_engine as gg

    need(
        library_pin == scope["binary"]["backend/CUDA"]
        and gg.file_sha256(str(model_path)) == scope["model"],
        "unexpected model or library",
    )
    guard.registered(engine, lib, path, scope)
    ref = wire.routes._reference(reference)["waves"][label]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": t.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for t in tasks
    ]
    need(
        sha(encode(prompts)) == ref["prompt_sha256"]
        and list(map(len, prompts)) == ref["lengths"],
        "prompt drift",
    )

    def run(shapes):
        answers = kernel._run(engine, tokenizer, tasks, split, prompts)
        result = {**ref, "reference": answers, "full_shapes": shapes}
        need(encode(result) == encode(ref), "reference mismatch")
        return result

    engine._clear()
    with (
        kernel.observe(
            engine, lambda: None, lambda _: contextlib.nullcontext(), lambda: None
        ) as (_, shapes),
        device.observe_inputs(engine) as control,
    ):
        run(shapes)

    def single(i, role):
        bound = ticket(scope, label, ref, control, i)
        wall = []
        frames = bytearray()

        def mark(name):
            need(name.startswith(kernel.MARK), "unbound annotation")
            return region(
                torch,
                lib,
                bound,
                label,
                ref,
                int(name.removeprefix(kernel.MARK)),
                role == "B",
                frames,
                wall,
            )

        guard.registered(engine, lib, path, scope)
        engine._clear()
        torch.cuda.synchronize()
        with contextlib.ExitStack() as capture:
            prof = capture.enter_context(kernel._profile(torch))
            with (
                kernel.observe(engine, torch.cuda.synchronize, mark, capture.close) as (
                    calls,
                    shapes,
                ),
                device.observe_inputs(engine, control) as inputs,
            ):
                observed = run(shapes)
        need(encode(calls) == encode(trace.calls(ref)), "profile boundary drift")
        with tempfile.TemporaryDirectory() as temp:
            fn = Path(temp) / "trace.json"
            prof.export_chrome_trace(str(fn))
            raw = device.evidence.generation_bundle._read(fn, 512 << 20)
            data, sequence = project(json.loads(raw)["traceEvents"])
        guard.registered(engine, lib, path, scope)
        rec = {
            "observed": observed,
            "inputs": inputs,
            "trace": data,
            "wall": wall,
            "sequence": sequence,
        }
        packets = bytes(frames)
        payload = encode(rec)
        expected = seal(scope, label, i, payload, packets)
        need(
            save(i, role, payload, packets) == expected, "supervisor did not seal pass"
        )
        return role, rec, packets

    return compare(
        scope, label, ref, control, (single(i, role) for i, role in enumerate(SCHEDULE))
    )
