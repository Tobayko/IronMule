"""Simulate raw launches with V77 prompt geometry and entirely artificial clocks.

The decode scaffolding exercises the boundary and the known Q4_K count
only. No device performance, timestamp, or routing decision is inferred.
"""

import contextlib
from types import SimpleNamespace

from ironmule._experience_store import encode, sha

from . import dream_coverage134 as cov
from . import dream_sim131 as old
from .dream_match import need

bias = cov.bias
trace = cov.trace
SPAN = 20_000
GAP = 30_000


def native(shape, templates, armed):
    if not shape["prompt"]:
        if shape["decode"] == 16:
            for _ in range(40):
                yield (
                    "void mul_mat_q<(ggml_type)12, 8, false, (ggml_prec)30, true, false>(sim)",
                    [272, 8, 1],
                    [32, 8, 1],
                )
        yield ("decode scaffold", [1, 1, 1], [32, 1, 1])
        return
    ordinal = 0
    for signature in templates[cov.shape_key(shape)]:
        yield signature
        if armed and trace.special(signature[0]):
            yield (f"void im125_snapshot<{ordinal}>(sim)", [32, 1, 1], [128, 1, 1])
            ordinal += 1


def trial(scope, label, ref, inputs, step, templates):
    need(scope["kind"] == "simulation", "only synthetic fixtures")
    role = bias.SCHEDULE[step]
    armed = role == "B"
    bound = bias.ticket(scope, label, ref, inputs, step)
    clock = old.Clock()
    torch = SimpleNamespace(
        profiler=SimpleNamespace(record_function=contextlib.nullcontext)
    )
    events, wall, frames = [], [], bytearray()
    for i, shape in enumerate(trace.calls(ref)):
        base = GAP * i + 1000
        clock.index = i
        clock.now = (step + 1) * 10**10 + base * 1000
        with bias.region(
            torch, clock, bound, label, ref, i, armed, frames, wall, clock.read
        ):
            clock.now += SPAN * 1000
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": wall[-1][0],
                "ts": base,
                "dur": SPAN,
            }
        )
        for j, (name, grid, block) in enumerate(native(shape, templates, armed)):
            c = i * 5000 + j + 1
            args = {"correlation": c}
            at = base + 5 * j + 1
            events.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "cudaLaunchKernel",
                    "tid": 7,
                    "ts": at,
                    "dur": 1,
                    "args": args,
                }
            )
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": name,
                    "ts": at + 2,
                    "dur": 2,
                    "args": dict(
                        args, device=0, context=1, stream=7, grid=grid, block=block
                    ),
                }
            )
    return role, events, wall, bytes(frames)


def compact(ref, inputs, events, wall):
    data, seq = bias.project(events)
    return {
        "observed": ref,
        "inputs": inputs,
        "wall": wall,
        "trace": data,
        "sequence": seq,
    }


def fixture(label, ref):
    scope = old.sim.fixtures.simulation()
    inputs = [
        sha(encode(["synthetic", label, i, f]))
        for i, f in enumerate(ref["full_shapes"])
    ]
    return scope, inputs


def _wave(label, ref, reference, catalog, templates):
    scope, inputs = fixture(label, ref)

    def retain(step, role, data, record, packets):
        return cov.receipt(scope, label, step, data, record, packets)

    collector = cov.Capture(scope, label, reference, encode(catalog) + b"\n", retain)

    def passes():
        for i, role in enumerate(bias.SCHEDULE):
            name, events, wall, packets = trial(scope, label, ref, inputs, i, templates)
            record = compact(ref, inputs, events, wall)
            payload = encode(record)
            collector.pending = encode({"traceEvents": events})
            del events
            pin = collector.save(i, name, payload, packets)
            need(
                pin == bias.seal(scope, label, i, payload, packets),
                "wrong synthetic seal",
            )
            yield role, record, packets

    report = bias.compare(scope, label, ref, inputs, passes())
    return report, collector


def exercise(raw, reference):
    catalog, templates = cov.inventory(raw, reference)
    waves = cov.routes._reference(reference)["waves"]
    proofs = []
    comparisons = 0
    for label, ref in sorted(waves.items()):
        report, collector = _wave(label, ref, reference, catalog, templates)
        need(
            report["kind"] == "simulation"
            and report["next"] == "pause"
            and not report["performance_evidence"]
            and len(collector.proofs) == 6,
            "unsupported claim",
        )
        for diff in report["differences"]:
            d = diff["delta_ns"]
            need(
                d["finish_ns"] == d["wall_ns"] == old.DELAY
                and d["matrix_ns"] == 0
                and d["other_ns"] == 0
                and d["witness_ns"] == 78_000,
                "unrecognized synthetic delay",
            )
            comparisons += 1
        proofs.extend(collector.proofs)
    checked = sum(p["checked"] for p in proofs)
    need(
        checked == catalog["kernels"] * 6
        and comparisons == 304
        and len({p["pin"] for p in proofs}) == len(proofs) == 72,
        "missing pass",
    )
    return {
        "kind": "simulation",
        "protocol": bias.protocol(),
        "archive": cov.PROFILE,
        "catalog": cov.CATALOG,
        "seals": sha(encode(proofs)),
        "prompt_signatures_checked": checked,
        "passes": len(proofs),
        "waves": len(waves),
        "comparisons": comparisons,
        "synthetic_copy_delay_ns": old.DELAY,
        "clock_consistent": all(p["offset_slack_ns"] == 0 for p in proofs),
        "device_execution": False,
        "training_labels": 0,
        "decode_sequence_verified": False,
        "performance_evidence": False,
        "event_loss_excluded": False,
        "next": "pause",
    }


def challenge(raw, reference):
    """Ablate a launch pair in the same 110-row marker of every synthetic arm.

    Keep the signed V131 reader as the baseline. A common omission in all six
    arms should survive its sequence-equality test, but fail external coverage.
    """
    catalog, templates = cov.inventory(raw, reference)
    label = "44021-mixed16"
    ref = cov.routes._reference(reference)["waves"][label]
    scope, inputs = fixture(label, ref)
    index = next(i for i, s in enumerate(trace.calls(ref)) if s["prompt"] == 110)
    failures = []
    signatures = set()

    def ablated():
        for i in range(len(bias.SCHEDULE)):
            role, events, wall, packets = trial(scope, label, ref, inputs, i, templates)
            bound = bias.ticket(scope, label, ref, inputs, i)
            target = next(
                j
                for j, e in enumerate(events)
                if e["cat"] == "kernel" and e["args"]["correlation"] == index * 5000 + 1
            )
            kernel = events[target]
            need(
                not trace.special(kernel["name"])
                and events[target - 1]["args"]["correlation"]
                == kernel["args"]["correlation"],
                "unexpected ablation",
            )
            signatures.add(
                sha(
                    encode(
                        [
                            kernel["name"],
                            kernel["args"]["grid"],
                            kernel["args"]["block"],
                        ]
                    )
                )
            )
            if i == 0:
                # The corresponding host launch survives only in this control.
                one = events[:target] + events[target + 1 :]
                need(
                    bias.project(one)
                    == bias.project(events[: target - 1] + events[target + 1 :]),
                    "compact baseline changed",
                )
                try:
                    cov.project(one, ref, label, bound, wall, catalog)
                except ValueError as exc:
                    need("orphan" in str(exc), "wrong orphan diagnosis")
                else:
                    raise ValueError("missed orphan")
                shifted = [row.copy() for row in wall]
                shifted[index][1:] = [v + 1 for v in shifted[index][1:]]
                bias.verify_pass(
                    ref,
                    label,
                    bound,
                    False,
                    compact(ref, inputs, events, shifted),
                    packets,
                    0,
                )
                try:
                    cov.project(events, ref, label, bound, shifted, catalog)
                except ValueError as exc:
                    need("offset" in str(exc), "wrong clock diagnosis")
                else:
                    raise ValueError("missed independent clock shift")
            del events[target - 1 : target + 1]
            try:
                cov.project(events, ref, label, bound, wall, catalog)
            except ValueError as exc:
                need(
                    "unmatched prompt sequence" in str(exc), "wrong omission diagnosis"
                )
                failures.append(i)
            else:
                raise ValueError("missed common omission")
            yield role, compact(ref, inputs, events, wall), packets

    baseline = bias.compare(scope, label, ref, inputs, ablated())
    need(
        failures == list(range(6))
        and len(signatures) == 1
        and baseline["next"] == "pause"
        and baseline["kind"] == "simulation",
        "invalid ablation",
    )
    return {
        "kind": "simulation",
        "case": label,
        "marker": index,
        "rows": 110,
        "removed": signatures.pop(),
        "ordinary_launch_and_kernel": True,
        "old_comparison_completed": True,
        "new_refusals": failures,
        "orphan_detected": True,
        "clock_shift_detected_ns": 1,
        "timing_gain_claimed": False,
        "actual_device_loss_known": False,
        "next": "pause",
    }
