"""Diagnostic only. Join V125 Q4 maps to the ordered V143 host submissions.

The backend could reorder tokens between those boundaries. Even a sealed
projection never verifies ownership on device, issue order, or cache hits.
"""

from pathlib import Path

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_edges155 as edges
from . import dream_reuse174 as reuse
from .dream_match import need

bias = edges.bias
wire = bias.wire


def project(frame, key, plan):
    need(
        len(plan) == 2
        and all(
            len(row) == 3
            and all(type(v) is int for v in row)
            and 0 <= row[0] < 16
            and row[1] == 0
            and 1 <= row[2] <= 255
            for row in plan
        )
        and plan[0][0] != plan[1][0],
        "ambiguous owners",
    )
    left, right = (row[2] for row in plan)
    n = left + right
    need(n <= 256, "large projection")
    verified = wire.unpack(frame, n, 8, key)
    need(
        np.all(
            np.frombuffer(frame, "<i4").reshape(wire.LAYERS, -1)[:, 4]
            == bias.guard.PITCH
        ),
        "foreign pitch",
    )
    cells = np.frombuffer(frame, "<i4").reshape(wire.LAYERS, wire.words(n, 8))
    end = 16 + 4 * (n + 256)
    slots = []
    for row, proof in zip(cells, verified, strict=True):
        table = row[16:end].reshape(-1, 4).tolist()
        dst = row[end : end + 8 * n].tolist()
        value = reuse.census(table, dst, left, right)
        need(all(value[k] == proof[k] for k in ("active", "busy")), "counter mismatch")
        slots.append(
            dict(
                slot=proof["slot"],
                routing=proof["routing"],
                table=sha(row[16:end].tobytes()),
                **value,
            )
        )
    return slots


def describe(scope, label, ref, i, record, packets, attachment):
    need(
        type(i) is int and 0 <= i < len(bias.SCHEDULE) and type(packets) is bytes,
        "invalid pass",
    )
    log = edges.host.parse(record)
    side = edges.host.parse(attachment)
    edges.host.validate(ref, label, log, side)
    result = {
        "kind": scope["kind"],
        "host_order_preserved": None,
        "cache_hits": None,
        "basis": "conditional_contiguous_q4_only",
        "pairs": [],
    }
    if bias.SCHEDULE[i] != "B":
        need(not packets, "control wrote routes")
        return result
    need(ref["width"] == 8, "not J8")
    bound = bias.ticket(scope, label, ref, log["inputs"], i)
    bias.guard.layout(packets, ref)
    rows = edges.trace.join(log["trace"], packets, ref, bound, label)
    offset = 0
    for row in rows:
        index = row["index"]
        n = row["shape"]["prompt"]
        end = offset + 4 * wire.LAYERS * wire.words(n, 8)
        plan = side["calls"][index][1]
        if len(plan) == 2:
            slots = project(packets[offset:end], row["ticket"], plan)
            need(
                [s["routing"] for s in slots] == [s["routing"] for s in row["slots"]],
                "unmatched map",
            )
            result["pairs"].append({"index": index, "submission": plan, "slots": slots})
        offset = end
    need(offset == len(packets) and result["pairs"], "missing pair")
    return result


def receipt(scope, label, i, raw, record, packets, attachment, proof, data):
    pin = edges.receipt(scope, label, i, raw, record, packets, attachment, proof)
    need(type(data) is bytes and 0 < len(data) < 1 << 20, "bad reuse proof")
    files = [
        sha(Path(k).read_bytes())
        for k in (__file__, reuse.__file__, reuse.device.__file__)
    ]
    return sha(encode(["share175", files, pin, sha(data)]))


class Capture(edges.Capture):
    """Retain the complete V155 chain. Return only after both orders agree."""

    def __init__(self, scope, label, reference, catalog, report, retain):
        need(callable(retain), "missing reuse supervisor")
        self.projections = []
        self.share_pins = []

        def seal(i, role, raw, record, packets, attachment, proof):
            args = (scope, label, i, raw, record, packets, attachment, proof)
            view = describe(scope, label, self.ref, i, record, packets, attachment)
            data = encode(view)
            pin = receipt(*args, data)
            need(
                retain(i, role, raw, record, packets, attachment, proof, data) == pin,
                "unsealed reuse",
            )
            if role == "B":
                self.projections.append(sha(data))
                need(len(set(self.projections)) == 1, "inconsistent split")
            self.share_pins.append(pin)
            return edges.receipt(*args)

        super().__init__(scope, label, reference, catalog, report, seal)

    def _once(self, engine, runner, ref, clock):
        result, prior = super()._once(engine, runner, ref, clock)
        need(
            len(self.projections) == 2
            and len(set(self.share_pins)) == len(self.share_pins) == len(bias.SCHEDULE),
            "incomplete reuse",
        )
        return result, {
            **prior,
            "conditional_split": self.projections[0],
            "share_pins": self.share_pins.copy(),
        }
