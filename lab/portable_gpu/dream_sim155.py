"""Simulate a positional loss hidden by stable aggregate launch counts.

Real CPU request scheduler, V77 geometry and fabricated events. The old
path receives all six perturbed traces. A second clean series exercises
the extended path. Rejections are replayed on sealed descriptors only.
"""

import contextlib

from ironmule._experience_store import encode, sha

from . import dream_edges155 as edges
from . import dream_host142 as host
from . import dream_sim139 as prior
from .dream_match import need

bias = edges.bias
label = prior.LABEL


def nest(events, swap):
    """Move one nested API layer in each phase. Keep every kernel identical."""
    selected = [[], []]
    lookup = {}
    for e in events:
        if e["cat"] == "cuda_runtime":
            lookup[e["args"]["correlation"]] = e
        if e["cat"] != "kernel" or edges.trace.special(e["name"]):
            continue
        c = e["args"]["correlation"]
        phase = selected[int(c >= 100000)]
        if len(phase) < 2:
            phase.append(lookup[c])
    for phase in selected:
        need(len(phase) == 2, "insufficient ordinary launches")
        events.append(
            {**phase[int(swap)], "cat": "cuda_driver", "name": "cuLaunchKernel"}
        )


def compare(proofs):
    series = edges.Series()
    for i, (role, item) in enumerate(zip(bias.SCHEDULE, proofs, strict=True)):
        series.add(i, role, item)
    return series.finish()


def run(raw, reference, report):
    catalog, templates, decodes = prior.geometry(raw, reference)
    ref = prior.cov.routes._reference(reference)["waves"][label]
    scope, _ = prior.sim.fixture(label, ref)
    need(scope["kind"] == "simulation", "only synthetic")
    first = 2
    prompts, mock = host.fixture(
        ref["lengths"], [r["tokens"] for r in ref["reference"]], first
    )
    need(
        mock["full_shapes"] == ref["full_shapes"]
        and mock["prompt_sha256"] != ref["prompt_sha256"],
        "fixture identity",
    )
    changed = []
    clean = []
    seals = []

    def supervisor(i, role, data, record, packets, attachment, proof=None):
        expected = edges.describe(scope, label, ref, i, data, record)
        args = (scope, label, i, data, record, packets, attachment)
        if proof is not None:
            need(encode(expected) == proof, "independent supervisor disagreement")
            clean.append(expected)
            return edges.receipt(*args, proof)
        changed.append(expected)
        return edges.host.receipt(*args)

    def exercise(old):
        engine = host.engine()
        cls = edges.host.Capture if old else edges.Capture
        witness = cls(scope, label, reference, catalog, report, supervisor)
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
                host.serve(engine, first, prompts, mock)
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
                    nest(events, old and i % 2 == 1)
                    record = prior.sim.compact(ref, inputs, events, wall)
                    payload = encode(record)
                    seals.append(sha(payload))
                    witness.pending = encode({"traceEvents": events})
                    del events, base
                    need(
                        witness.save(i, role, payload, packets)
                        == bias.seal(scope, label, i, payload, packets),
                        "wrong parent seal",
                    )
                    yield role, record, packets

            return bias.compare(scope, label, ref, inputs, stream())

        result, proof = witness._once(engine, collect, mock, lambda: ticks.pop(0))
        need(
            witness.failed and len(engine.boundary) == 7 * len(mock["full_shapes"]),
            "incomplete series",
        )
        return result, proof, witness.proofs

    before, old_proof, old_counts = exercise(True)
    after, new_proof, new_counts = exercise(False)
    need(
        before == after
        and seals[:6] == seals[6:]
        and len(seals) == 12
        and old_proof["control_and_passes"] == new_proof["control_and_passes"] == 7
        and new_proof["api"] == compare(clean),
        "unmatched controls",
    )
    rejected = []
    for i, (a, b, old, new) in enumerate(
        zip(changed, clean, old_counts, new_counts, strict=True)
    ):
        need(
            a["counts"] == b["counts"] == old["launches"] == new["launches"]
            and a["counts"]["nested"] == 2
            and a["probe"] == b["probe"],
            "unmatched API counts",
        )
        if i % 2 == 0:
            need(a == b, "changed control")
            continue
        need(
            sum(x != y for x, y in zip(a["body"], b["body"], strict=True)) == 2,
            "wrong phase change",
        )
        try:
            compare(clean[:i] + [a] + clean[i + 1 :])
        except ValueError as exc:
            need("underlying launch API drift" in str(exc), "different rejection")
            rejected.append(i)
        else:
            raise ValueError("missed layer swap")
    need(rejected == [1, 3, 5], "missing negative control")
    return {
        "case": label,
        "kind": "simulation",
        "protocol": bias.protocol(),
        "old_completed": True,
        "equal_compact_records": seals[:6],
        "prior_pins": old_proof["host_receipts"],
        "shifted": changed,
        "clean": clean,
        "extended": new_proof,
        "rejected": rejected,
        "both_phases_changed": True,
        "common_loss_excluded": False,
        "next": "pause",
        "performance_evidence": False,
        "training_labels": 0,
        "device_execution": False,
    }
