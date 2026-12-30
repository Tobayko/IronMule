"""One real CPU scheduler, simulated launch events, ordered host rows and fake routes."""

import contextlib
import json

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_share175 as share
from . import dream_sim155 as sim
from .dream_match import need

prior = sim.prior
bias = share.bias
label = sim.label


def fill(frame):
    """Keep each slot's challenge, dimensions and pitch. Replace its synthetic body."""
    rows = np.frombuffer(frame, "<i4").reshape(39, share.wire.words(110, 8)).copy()
    patterns = []
    for a, b in list(share.reuse.examples())[:3]:
        picks, table, dst, inverse = share.reuse.witness(55, 55, a, b)
        patterns.append(
            np.concatenate(
                [np.asarray(x).reshape(-1) for x in (table, dst, inverse, picks)]
            )
        )
    for j, row in enumerate(rows):
        row[16:] = patterns[j % 3]
    return rows.tobytes()


def change(packets, ref):
    data = bytearray(packets)
    start = 0
    count = 0
    for shape in prior.cov.trace.calls(ref):
        n = shape["prompt"]
        if not n:
            continue
        end = start + 4 * share.wire.LAYERS * share.wire.words(n, 8)
        if n == 110:
            data[start:end] = fill(data[start:end])
            count += 1
        start = end
    need(start == len(data) and count == 2, "wrong fixture")
    return bytes(data)


def run(raw, reference, report):
    catalog, templates, decodes = prior.geometry(raw, reference)
    ref = prior.cov.routes._reference(reference)["waves"][label]
    scope, _ = prior.sim.fixture(label, ref)
    need(scope["kind"] == "simulation", "only synthetic")
    first = 2
    prompts, mock = sim.host.fixture(
        ref["lengths"], [r["tokens"] for r in ref["reference"]], first
    )
    need(
        mock["full_shapes"] == ref["full_shapes"]
        and mock["prompt_sha256"] != ref["prompt_sha256"],
        "fixture identity",
    )
    history = []

    def supervisor(i, role, data, record, packets, attachment, proof, projection):
        view = json.loads(projection)
        need(
            view["kind"] == "simulation"
            and view["host_order_preserved"] is None
            and view["cache_hits"] is None,
            "inflated claim",
        )
        pairs = [
            v for v in view["pairs"] if [row[2] for row in v["submission"]] == [55, 55]
        ]
        need(len(pairs) == (2 if role == "B" else 0), "unpaired coverage")
        details = []
        for pair in pairs:
            slots = pair["slots"]
            need(
                [(s["shared"], s["mixed"], s["mixed_q4_ctas"]) for s in slots]
                == [(0, 0, 0), (22, 0, 0), (22, 22, 176)] * 13
                and len({s["table"] for s in slots}) == 1
                and len({s["routing"] for s in slots}) == 3,
                "mistaken ownership",
            )
            details.append(
                {
                    "index": pair["index"],
                    "slot_digest": sha(encode(slots)),
                    "slots": slots[:3],
                    "repeats": 13,
                }
            )
        history.append({"role": role, "projection": sha(projection), "pairs": details})
        return share.receipt(
            scope, label, i, data, record, packets, attachment, proof, projection
        )

    engine = sim.host.engine()
    witness = share.Capture(scope, label, reference, catalog, report, supervisor)
    ticks = []

    def wave(expected=None):
        with (
            bias.kernel.observe(
                engine,
                lambda: None,
                lambda _: contextlib.nullcontext(),
                lambda: None,
            ) as (_, shapes),
            bias.device.observe_inputs(engine, expected) as actual,
        ):
            sim.host.serve(engine, first, prompts, mock)
        need(not ticks and shapes == ref["full_shapes"], "shape drift")
        return actual

    def collect():
        ticks[:] = range(1, 1 + 2 * len(mock["full_shapes"]))
        inputs = wave()

        def stream():
            for i in range(len(bias.SCHEDULE)):
                role, base, wall, packets = prior.sim.trial(
                    scope, label, ref, inputs, i, templates
                )
                ticks[:] = [
                    t for _, start, _, _, end in wall for t in (start - 1, end + 1)
                ]
                wave(inputs)
                events = prior.replace(base, decodes, False)
                sim.nest(events, False)
                record = prior.sim.compact(ref, inputs, events, wall)
                payload = encode(record)
                if role == "B":
                    packets = change(packets, ref)
                witness.pending = encode({"traceEvents": events})
                del events, base
                need(
                    witness.save(i, role, payload, packets)
                    == bias.seal(scope, label, i, payload, packets),
                    "wrong parent seal",
                )
                yield role, record, packets

        return bias.compare(scope, label, ref, inputs, stream())

    _result, proof = witness._once(engine, collect, mock, lambda: ticks.pop(0))
    need(
        witness.failed and len(engine.boundary) == 7 * len(mock["full_shapes"]),
        "incomplete series",
    )
    need(
        len(history) == 6
        and history[1] == history[3]
        and proof["control_and_passes"] == 7,
        "missing repeat",
    )
    return {
        "kind": "simulation",
        "wave": label,
        "history": history,
        "pins": proof["share_pins"],
        "scheduler_calls": len(engine.boundary),
        "controls": proof["control_and_passes"],
        "conditional_split": proof["conditional_split"],
        "serving": False,
        "performance": False,
        "device": False,
    }
