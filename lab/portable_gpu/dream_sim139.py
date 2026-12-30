"""Exercise V139 with archived geometry, artificial dispatch times and simulated expert IDs."""

import json
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_decode139 as check
from . import dream_sim135 as sim
from .dream_match import need

bias = sim.bias
cov = check.cov
LABEL = "44021-2+14"


def geometry(raw, reference):
    catalog, templates = cov.inventory(raw, reference)
    with ZipFile(BytesIO(raw)) as archive:
        panel = json.loads(archive.read(LABEL + ".json"))
    decodes = {
        i: [panel["symbols"][idx] for _, _, idx in batch["events"]]
        for i, batch in enumerate(panel["batches"])
        if batch["decode"]
    }
    return encode(catalog) + b"\n", templates, decodes


def replace(events, decodes, omit):
    """Preserve the synthetic prompt fixture. Create decode events from geometry only."""
    markers = [e for e in events if e["cat"] == "user_annotation"]
    first = min(decodes)
    need(sorted(decodes) == list(range(first, len(markers))), "interleaved wave")
    boundary = markers[first]["ts"]
    rebuilt = [e for e in events if e["ts"] < boundary]
    for i, seq in decodes.items():
        marker = markers[i]
        rebuilt.append(marker)
        for j, (name, grid, block) in enumerate(seq):
            if omit and i == first + 3 and j == 0:
                need(
                    not cov.trace.special(name) and "im_compact" not in name,
                    "expected ordinary kernel",
                )
                continue
            c = 100000 + i * 10000 + j
            at = marker["ts"] + 1 + 2 * j
            need(at + 1 < marker["ts"] + marker["dur"], "synthetic bounds")
            rebuilt.append(
                {
                    "cat": "cuda_runtime",
                    "ph": "X",
                    "tid": 7,
                    "name": "cudaLaunchKernel",
                    "ts": at,
                    "dur": 0.25,
                    "args": {"correlation": c},
                }
            )
            rebuilt.append(
                {
                    "cat": "kernel",
                    "ph": "X",
                    "name": name,
                    "ts": at + 0.5,
                    "dur": 0.5,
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
    return rebuilt


def run(raw, reference, report):
    catalog, templates, decodes = geometry(raw, reference)
    ref = cov.routes._reference(reference)["waves"][LABEL]
    scope, inputs = sim.fixture(LABEL, ref)

    def supervisor(i, role, data, record, packets):
        return check.receipt(scope, LABEL, i, data, record, packets)

    def older(i, role, data, record, packets):
        return cov.receipt(scope, LABEL, i, data, record, packets)

    valid = check.Capture(scope, LABEL, reference, catalog, report, supervisor)
    old = cov.Capture(scope, LABEL, reference, catalog, older)
    rejected = []

    def stream(omit):
        for i in range(len(bias.SCHEDULE)):
            role, base, wall, packets = sim.trial(
                scope, LABEL, ref, inputs, i, templates
            )
            events = replace(base, decodes, omit)
            record = sim.compact(ref, inputs, events, wall)
            payload = encode(record)
            exported = encode({"traceEvents": events})
            del events, base
            capture = old if omit else valid
            capture.pending = exported
            need(
                capture.save(i, role, payload, packets)
                == bias.seal(scope, LABEL, i, payload, packets),
                "previous control failed",
            )
            if omit:
                # Check all six faulty projections independently. Never reopen
                # a rejected collector or run a subset of a measurement panel.
                basis = json.loads(report)["basis"][check.cost.opposite(LABEL)]
                try:
                    check.projected(scope, LABEL, ref, i, record, basis)
                except ValueError as exc:
                    need("decode sequence mismatch" in str(exc), "wrong refusal")
                    rejected.append(i)
                else:
                    raise ValueError("decode omission accepted")
            yield role, record, packets

    normal = bias.compare(scope, LABEL, ref, inputs, stream(False))
    ablated = bias.compare(scope, LABEL, ref, inputs, stream(True))
    need(
        normal["differences"] == ablated["differences"]
        and normal["kind"] == "simulation"
        and normal["next"] == ablated["next"] == "pause"
        and len(valid.decode_proofs) == len(old.proofs) == 6
        and rejected == list(range(6)),
        "incomplete ablation",
    )
    return {
        "kind": "simulation",
        "case": LABEL,
        "archive": cov.PROFILE,
        "basis": check.TRACE,
        "valid_passes": len(valid.decode_proofs),
        "prior_compact_passes_with_omission": len(old.proofs),
        "loss_refused": rejected,
        "phase": "decode",
        "step": 4,
        "width": 7,
        "expected": [1, 1, 1, 4],
        "proofs": valid.decode_proofs,
        "protocol": bias.protocol(),
        "seals": sha(encode(valid.proofs)),
        "event_loss_excluded": False,
        "device_execution": False,
        "training_labels": 0,
        "next": "pause",
    }
