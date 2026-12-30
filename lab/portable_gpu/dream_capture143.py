"""One private host witness for all seven runs, anchored to the V139 receipt.

A separate supervisor retains the unfiltered data. A receipt acknowledges
bytes, not a successful series. Only the complete V131 comparison returns
a diagnostic. No registry installation, model loading or activation.
"""

import threading
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_slots141 as slots
from .dream_match import need

check = slots.check
bias = check.bias
parse = slots.device.evidence._parse


def validate(ref, label, record, side):
    """Check all submitted IDs, including unmarked calls, against signed shapes."""
    first = check.decode.FIRST[label.split("-")[-1]]
    _, plan = slots.layout(
        ref["lengths"], [r["tokens"] for r in ref["reference"]], first
    )
    marked = len(check.cov.trace.calls(ref))
    need(
        set(side) == {"calls", "control_ns", "host_ns"}
        and len(record["wall"]) == marked
        and len(record["inputs"]) == len(plan)
        and encode(side["calls"])
        == encode(list(zip(record["inputs"], plan, strict=True)))
        and [slots.shape(r) for r in plan] == ref["full_shapes"],
        "incomplete host identity",
    )
    end = 0
    for name in ("control_ns", "host_ns"):
        need(len(side[name]) == len(plan), "incomplete host time")
        for i, (before, after) in enumerate(side[name]):
            need(
                type(before) is type(after) is int and end < before < after < 2**63,
                "unordered host time",
            )
            if name == "host_ns" and i < marked:
                _, start, begin, stop, finish = record["wall"][i]
                need(
                    before < start <= begin < stop <= finish < after,
                    "marker not nested",
                )
            end = after


def receipt(scope, label, step, raw, record, packets, attachment):
    parent = check.receipt(scope, label, step, raw, record, packets)
    need(
        type(attachment) is bytes and 0 < len(attachment) < 1 << 20,
        "bad slot attachment",
    )
    sources = [
        sha(Path(module).read_bytes())
        for module in (__file__, slots.__file__, slots.device.__file__)
    ]
    return sha(encode(["host143", sources, parent, sha(attachment)]))


class Capture(check.Capture):
    """Use paired on a private idle worker once. Fail closed even before save."""

    def __init__(self, scope, label, reference, catalog, report, retain):
        need(callable(retain), "missing host supervisor")
        self.used = False
        self.control = self.current = None
        self.slot_pins = []
        self.end = 0
        self.reference = reference

        def seal(step, role, raw, record, packets):
            need(self.current and self.control, "missing host run")
            side = {**self.current, "control_ns": self.control["host_ns"]}
            validate(self.ref, label, parse(record), side)
            attachment = encode(side)
            pin = receipt(scope, label, step, raw, record, packets, attachment)
            need(
                retain(step, role, raw, record, packets, attachment) == pin,
                "unsealed host receipt",
            )
            self._host_pin = pin
            return check.receipt(scope, label, step, raw, record, packets)

        super().__init__(scope, label, reference, catalog, report, seal)

    def save(self, step, role, record, packets):
        base = super().save(step, role, record, packets)
        self.slot_pins.append(self._host_pin)
        self.current = None
        return base

    def _once(self, engine, runner, ref, clock):
        need(
            not self.used
            and not self.failed
            and engine.observer is None
            and "run" not in vars(engine)
            and self.pending is None,
            "busy or closed worker",
        )
        self.used = True
        original = engine.run
        first = check.decode.FIRST[self.label.split("-")[-1]]
        thread = threading.get_ident()
        busy = False

        def run(*args, **kwargs):
            nonlocal busy
            need(
                not busy
                and not self.failed
                and threading.get_ident() == thread
                and self.current is None
                and len(self.slot_pins) < len(bias.SCHEDULE),
                "unexpected run",
            )
            busy = True
            served, item = slots.observe_run(
                engine, original, args, kwargs, ref, first, clock=clock
            )
            need(item["host_ns"][0][0] > self.end, "overlapping runs")
            self.end = item["host_ns"][-1][1]
            if self.control is None:
                self.control = item
            else:
                need(item["calls"] == self.control["calls"], "host replay drift")
                self.current = item
            busy = False
            return served

        try:
            with slots.install(engine, "run", run):
                result = runner()
            need(
                not busy
                and not self.failed
                and self.pending is self.current is None
                and len(self.slot_pins)
                == len(set(self.slot_pins))
                == len(self.decode_proofs)
                == len(self.proofs)
                == 6
                and result["kind"] == self.scope["kind"]
                and result["next"] == "pause"
                and not result["performance_evidence"]
                and not result["launch_authorized"],
                "incomplete series",
            )
            return result, {
                "kind": result["kind"],
                "host_receipts": self.slot_pins.copy(),
                "control_and_passes": 1 + len(self.proofs),
                "calls_per_run": len(self.control["calls"]),
                "matched_decode_receipts": sha(encode(self.decode_proofs)),
                "physical_kv_confirmed": False,
                "event_loss_excluded": False,
                "performance_evidence": False,
                "training_labels": 0,
                "next": "pause",
            }
        finally:
            self.failed = True
            self.control = self.current = self.pending = None

    def paired(
        self,
        torch,
        lib,
        engine,
        tokenizer,
        tasks,
        split,
        path,
        *,
        model_path,
        library_pin,
    ):
        need(self.scope["kind"] == "diagnostic", "wrong scope")

        def collect():
            return bias.paired(
                self.attach(torch),
                lib,
                engine,
                tokenizer,
                tasks,
                split,
                self.label,
                self.scope,
                self.reference,
                path,
                self.save,
                model_path=model_path,
                library_pin=library_pin,
            )

        return self._once(engine, collect, self.ref, time.perf_counter_ns)
