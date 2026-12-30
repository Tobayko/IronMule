"""Fault injection on a synthetic 2+14 panel using the real host scheduler.

The mock AM1 intentionally ignores seq_id. This separates slot detection
from a wrong answer or a width change. No model or device is involved.
"""

import contextlib

from ironmule._experience_store import encode, sha

from . import dream_capture143 as capture
from . import dream_host142 as host
from . import dream_sim139 as prior
from .dream_match import need

bias = capture.bias
label = prior.LABEL


def corrupt(engine):
    """Use one already freed ID, leaving the four decode widths intact."""
    decode = engine._decode_once
    before = [1, 7, 9, 12, 13, 14, 15]
    after = [0, *before[1:]]
    need(
        capture.check.decode.groups(before)
        == capture.check.decode.groups(after)
        == [1, 1, 1, 4],
        "different segmentation",
    )
    engine.changes = 0

    def mutated(rows, **kwargs):
        if [r[2] for r in rows] == before:
            t, p, _, output = rows[0]
            need(p == 58 and 0 in engine._free, "unexpected injection boundary")
            rows = [(t, p, 0, output), *rows[1:]]
            engine.changes += 1
        return decode(rows, **kwargs)

    engine._decode_once = mutated


def run(raw, reference, report):
    catalog, templates, decodes = prior.geometry(raw, reference)
    ref = prior.cov.routes._reference(reference)["waves"][label]
    scope, _ = prior.sim.fixture(label, ref)
    need(scope["kind"] == "simulation", "only simulated scope")
    first = 2
    prompts, mock = host.fixture(
        ref["lengths"], [r["tokens"] for r in ref["reference"]], first
    )
    need(
        mock["full_shapes"] == ref["full_shapes"]
        and mock["prompt_sha256"] != ref["prompt_sha256"],
        "fixture identity",
    )
    clock = []

    def tick():
        return clock.pop(0)

    def supervisor(i, role, data, record, packets, attachment):
        return capture.receipt(scope, label, i, data, record, packets, attachment)

    def earlier(i, role, data, record, packets):
        return capture.check.receipt(scope, label, i, data, record, packets)

    def collect(e, witness):
        def wave(expected=None):
            with (
                bias.kernel.observe(
                    e, lambda: None, lambda _: contextlib.nullcontext(), lambda: None
                ) as (_, shapes),
                bias.device.observe_inputs(e, expected) as actual,
            ):
                host.serve(e, first, prompts, mock)
            need(shapes == ref["full_shapes"], "shape drift")
            return actual

        clock[:] = list(range(1, 1 + 2 * len(mock["full_shapes"])))
        inputs = wave()

        def stream():
            for i in range(len(bias.SCHEDULE)):
                role, base, wall, packets = prior.sim.trial(
                    scope, label, ref, inputs, i, templates
                )
                clock[:] = [
                    t for _, start, _, _, end in wall for t in (start - 1, end + 1)
                ]
                wave(inputs)
                events = prior.replace(base, decodes, False)
                record = prior.sim.compact(ref, inputs, events, wall)
                payload = encode(record)
                witness.pending = encode({"traceEvents": events})
                del events, base
                need(
                    witness.save(i, role, payload, packets)
                    == bias.seal(scope, label, i, payload, packets),
                    "prior seal failed",
                )
                yield role, record, packets

        return bias.compare(scope, label, ref, inputs, stream())

    e = host.engine()
    new = capture.Capture(scope, label, reference, catalog, report, supervisor)
    clean, proof = new._once(e, lambda: collect(e, new), mock, tick)
    need(
        not clock and len(e.boundary) == 7 * len(ref["full_shapes"]),
        "missing host calls",
    )
    old = capture.check.Capture(scope, label, reference, catalog, report, earlier)
    changed = host.engine()
    corrupt(changed)
    faulty = collect(changed, old)
    need(
        changed.changes == 7
        and len(old.decode_proofs) == 6
        and faulty["differences"] == clean["differences"],
        "altered controls",
    )
    bad = capture.Capture(scope, label, reference, catalog, report, supervisor)
    failed = host.engine()
    corrupt(failed)
    try:
        bad._once(failed, lambda: collect(failed, bad), mock, tick)
    except ValueError as exc:
        need(
            "slot, position or terminal row changed" in str(exc)
            and failed.changes == 1
            and bad.failed
            and not bad.slot_pins
            and "run" not in vars(failed),
            "wrong refusal",
        )
    else:
        raise ValueError("unavailable slot accepted")
    return {
        **proof,
        "case": label,
        "basis": capture.check.TRACE,
        "prior_receipts_with_wrong_id": len(old.proofs),
        "prior_digest": sha(encode(old.decode_proofs)),
        "id_replaced_in_runs": changed.changes,
        "changed_id": [1, 0],
        "widths": [1, 1, 1, 4],
        "decode": 4,
        "stopped_before_first_profile": True,
        "device_execution": False,
        "artificial_tokens_and_clocks": True,
        "protocol": bias.protocol(),
    }
