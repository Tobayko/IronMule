"""One artificial prompt series using V77 launch shapes. No real GPU measurements."""

from ironmule._experience_store import encode, sha

from . import dream_dual183 as reader
from . import dream_vectors182 as fixtures
from .dream_match import need


def generate(template, n, width, key, armed):
    parts = reader.layout(template, n, width)
    seq = []
    ordinal = 0
    for i, signature in enumerate(template):
        seq.append(signature)
        if armed and parts.get(i, "").endswith("_matrix"):
            seq.append(
                [f"void im181_snapshot<{ordinal}>(sim)", [32, 1, 1], [128, 1, 1]]
            )
            ordinal += 1
    events = [
        {
            "ph": "X",
            "cat": "user_annotation",
            "name": reader.PREFIX + key,
            "ts": 10,
            "dur": 10 * len(seq) + 10,
        }
    ]
    for c, (name, grid, block) in enumerate(seq, 1):
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "pid": 11,
                "tid": 7,
                "ts": 10 * c + 1,
                "dur": 1,
                "args": {"correlation": c},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": name,
                "ts": 10 * c + 3,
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
    return events


def run(profile, reference, selected):
    label = "44021-2+14"
    ref = reader.cov.routes._reference(reference)["waves"][label]
    inputs = [sha(encode(["synthetic", i])) for i in range(len(ref["full_shapes"]))]
    series = reader.Series(profile, reference, label, 5, sha(b"synthetic181"), inputs)
    need(series.n == 110 and series.width == 8, "unexpected shape")
    pairs = [(u, d) for _, u, d, _ in fixtures.cases(selected)[:39]]
    for role in reader.steps:
        key = series.key()
        armed = role == "B"
        packet = fixtures.packet(pairs, 110, 8, key)[1] if armed else b""
        raw = encode({"traceEvents": generate(series.template, 110, 8, key, armed)})
        series.add(role, raw, packet)
    result = series.finish()
    for role, proof in zip(reader.steps, result["passes"], strict=True):
        times = proof["partition_ns"]
        need(
            times.get("observer", 0) == (156000 if role == "B" else 0)
            and sum(times.values()) == proof["span_ns"]
            and all(
                times[k] == 78000
                for k in (
                    "q4_map",
                    "q4_quantize",
                    "q4_matrix",
                    "q5_map",
                    "q5_quantize",
                    "q5_matrix",
                )
            ),
            "wrong attribution",
        )
    return {
        "kind": "simulation",
        "orders": list(reader.steps),
        "label": label,
        "index": 5,
        **result,
    }
