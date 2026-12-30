"""Append decode-order checks to a V134 capture without changing V131 or its gates."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_cost138 as cost
from .dream_match import need

decode = cost.decode
cov = cost.cov
bias = cov.bias
TRACE = "623d1ab3666fb3e254805cc3f01722d4d019caae2efb7c1b2eea77fb3127549f"


def require_groups(sequence, groups, basis):
    """Match complete ordered segment fingerprints, including output kernels."""
    offset = 0
    for width in groups:
        need(type(width) is int and str(width) in basis, "unknown segment width")
        expected = basis[str(width)]
        stop = offset + expected["count"]
        need(
            stop <= len(sequence) and cov.stamp(sequence[offset:stop]) == expected,
            "decode sequence mismatch",
        )
        offset = stop
    need(offset == len(sequence) and offset, "trailing or empty sequence")


def projected(scope, label, ref, step, record, basis):
    identity = bias.ticket(scope, label, ref, record["inputs"], step)
    trace = record["trace"]
    windows = cov.trace._windows(trace, ref, identity, label)
    signatures = {
        e[2]: h for e, h in zip(trace["kernels"], record["sequence"], strict=True)
    }
    history = decode.prediction(label, ref)
    index = checked = 0
    for shape, (_, _, events) in zip(cov.trace.calls(ref), windows, strict=True):
        if shape["decode"]:
            require_groups(
                [signatures[e[2]] for e in events], history[index]["widths"], basis
            )
            index += 1
            checked += len(events)
    need(index == len(history) and checked, "incomplete decode")
    return {
        "decode_markers": index,
        "checked_decode_events": checked,
        "expected_segments": sum(len(r["widths"]) for r in history),
        "other_seed": cost.opposite(label),
        "matched_archived_order": True,
        "device_loss_excluded": False,
        "physical_slots_observed": False,
    }


def receipt(scope, label, step, raw, record, packets):
    prev = cov.receipt(scope, label, step, raw, record, packets)
    code = [sha(Path(module.__file__).read_bytes()) for module in (decode, cost)]
    return sha(encode([sha(Path(__file__).read_bytes()), code, TRACE, prev]))


class Capture(cov.Capture):
    """The supervisor must independently return the extended receipt.

    Use attach(torch) and save as V131's arguments. Any failure closes the
    capture. No completeness or performance inference outside this protocol.
    """

    def __init__(self, scope, label, reference, catalog, report, retain):
        need(
            type(report) is bytes and sha(report) == TRACE and callable(retain),
            "unknown decode study",
        )
        basis = json.loads(report)["basis"][cost.opposite(label)]
        self.decode_proofs = []

        def checked(step, role, raw, record, packets):
            expected = receipt(scope, label, step, raw, record, packets)
            need(
                retain(step, role, raw, record, packets) == expected,
                "unsealed decode trace",
            )
            self._pass_proof = {
                "seal": expected,
                **projected(
                    scope,
                    label,
                    self.ref,
                    step,
                    bias.device.evidence._parse(record),
                    basis,
                ),
            }
            return cov.receipt(scope, label, step, raw, record, packets)

        super().__init__(scope, label, reference, catalog, checked)

    def save(self, step, role, record, packets):
        pin = super().save(step, role, record, packets)
        self.decode_proofs.append(self._pass_proof)
        return pin
