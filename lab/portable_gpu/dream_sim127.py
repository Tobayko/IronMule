"""Synthetic clocks and synthetic routes for a structural rehearsal. No measurements."""

from ironmule._experience_store import encode, sha

from . import dream_join127 as evidence
from . import dream_sim126 as fixtures
from .dream_match import need

trace = evidence.trace
wire = evidence.wire


def events_for(scope, label, ref):
    events = []
    raw = bytearray()
    for i, f in enumerate(trace.calls(ref)):
        n = f["prompt"]
        width = ref["width"] if n else 8
        base = 2000 * i + 100
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": trace.marker(scope, label, i, ref),
                "ts": base,
                "dur": 1000,
            }
        )
        if n:
            raw.extend(
                fixtures.packet(n, width, wire.ticket(scope, label, i, ref), i)[1]
            )
        count = 78 if n else 40 if f["decode"] == 16 else 0
        for seq in range(count):
            c = 1 + i * 100 + seq
            events.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "cudaLaunchKernel",
                    "tid": 7,
                    "ts": base + 4 * seq + 1,
                    "dur": 1,
                    "args": {"correlation": c},
                }
            )
            if n and seq % 2:
                name = f"void im125_snapshot<{seq // 2}>(sim)"
                grid, block = [32, 1, 1], [128, 1, 1]
            else:
                name = f"void mul_mat_q<(ggml_type)12, {width}, false, (ggml_prec)30, true, false>(sim)"
                grid, block = (
                    [256 + (8 * (n or 16) + width - 1) // width, 8, 1],
                    [32, 8, 1],
                )
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": name,
                    "ts": base + 4 * seq + 400,
                    "dur": 2,
                    "args": {
                        "device": 0,
                        "context": 1,
                        "stream": 7,
                        "correlation": c,
                        "grid": grid,
                        "block": block,
                    },
                }
            )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": "other",
                "ts": base + 800,
                "dur": 3,
                "args": {
                    "device": 0,
                    "context": 1,
                    "stream": 7,
                    "correlation": i * 100 + 99,
                },
            }
        )
    return events, bytes(raw)


def wave(label, ref, scope):
    need(scope["kind"] == "simulation", "only synthetic fixtures")
    inputs = [
        sha(encode(["synthetic", label, i, f]))
        for i, f in enumerate(ref["full_shapes"])
    ]
    bound = evidence.fingerprints(scope, label, ref, inputs)
    events, raw = events_for(bound, label, ref)
    return {
        "control": ref,
        "observed": ref,
        "inputs": inputs,
        "replay": inputs.copy(),
        "trace": trace.project(events),
    }, raw


def describe(reference):
    data = wire.routes._reference(reference)["waves"]
    calls = [
        (r["width"], f["prompt"])
        for r in data.values()
        for f in trace.calls(r)
        if f["prompt"]
    ]
    return {
        "kind": "simulation",
        "protocol": sha(encode(fixtures.simulation())),
        "waves": len(data),
        "response_fixtures": sum(len(r["reference"]) for r in data.values()),
        "prefill": len(calls),
        "slots": wire.LAYERS * len(calls),
        "pairs110": sum(n == 110 for w, n in calls),
        "decode_excluded": 40
        * sum(f["decode"] == 16 for r in data.values() for f in trace.calls(r)),
        "bytes": sum(4 * wire.LAYERS * wire.words(n, w) for w, n in calls),
        "next": "pause",
        "max_proposals": 0,
        "performance_evidence": False,
        "serving_authorized": False,
        "cause_confirmed": False,
        "device_execution": False,
    }


def rehearse(reference):
    scope = fixtures.simulation()
    data = wire.routes._reference(reference)["waves"]

    def records():
        for label in evidence.labels():
            yield label, *wave(label, data[label], scope)

    raw = evidence.build(scope, reference, records())
    result = evidence.replay(raw, sha(raw), scope)
    report = describe(reference)
    rows = [row for wave in result["waves"].values() for row in wave]
    need(
        len(result["waves"]) == report["waves"]
        and len(rows) == report["prefill"]
        and sum(len(r["slots"]) for r in rows) == report["slots"]
        and len({r["ticket"] for r in rows}) == len(rows),
        "incomplete rehearsal",
    )
    for r in rows:
        need(
            [
                r[k]
                for k in (
                    "matrix_ns",
                    "observer_ns",
                    "other_kernel_ns",
                    "unassigned_ns",
                    "span_ns",
                )
            ]
            == [78000, 78000, 3000, 841000, 1000000],
            "synthetic partition",
        )
    for k in (
        "kind",
        "serving_authorized",
        "performance_evidence",
        "cause_confirmed",
        "next",
        "max_proposals",
    ):
        need(result[k] == report[k], "unauthorized claim")
    return report


def legacy(raw, reference):
    """Only compare archived structure. Never match old durations to new routes."""
    import json
    from io import BytesIO
    from zipfile import ZipFile

    need(sha(raw) == wire.routes.PROFILE, "unexpected legacy trace")
    data = wire.routes._reference(reference)["waves"]
    counts = {"decode": 0, "prefill": 0}
    markers = 0
    with ZipFile(BytesIO(raw)) as archive:
        for label in evidence.labels():
            old = json.loads(archive.read(label + ".json"))
            ref = data[label]
            need(
                all(
                    encode(old[k]) == encode(ref[k])
                    for k in ("lengths", "prompt_sha256", "reference", "full_shapes")
                ),
                "legacy reference",
            )
            for shape, b in zip(trace.calls(ref), old["batches"], strict=True):
                need(all(b[k] == v for k, v in shape.items()), "legacy phase")
                markers += 1
                n = shape["prompt"]
                width = ref["width"] if n else 8
                launches = 0
                for event in b["events"]:
                    need(len(event) == 3, "unexpected legacy metadata")
                    symbol, grid, block = old["symbols"][event[2]]
                    if trace.special(symbol):
                        need(
                            symbol.startswith(
                                f"void mul_mat_q<(ggml_type)12, {width}, false, (ggml_prec)30, true, false>("
                            )
                            and grid
                            == [256 + (8 * (n or 16) + width - 1) // width, 8, 1]
                            and block == [32, 8, 1],
                            "legacy dispatch mismatch",
                        )
                        launches += 1
                need(
                    launches == (39 if n else 40 if shape["decode"] == 16 else 0),
                    "legacy launches",
                )
                counts["prefill" if n else "decode"] += launches
    # Even a correct original digest cannot supply the missing evidence.
    try:
        evidence.replay(raw, wire.routes.PROFILE, fixtures.simulation())
    except ValueError as exc:
        need("archive inventory" in str(exc), "unexpected rejection")
    else:
        raise ValueError("unbound device data accepted")
    return {
        "source": wire.routes.PROFILE,
        "markers": markers,
        "launches": counts,
        "legacy_accepted": False,
        "matched_clocks": 0,
        "kind": "archived_structure",
    }
