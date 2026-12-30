"""Private-context device child for the predeclared Q4_K intervention.

The caller supplies pipes, an empty process environment except for the
fixed vendor paths, no extra descriptors, and an independent hard timeout.
No program names, weights, commands or thresholds come from the caller.
The parent validates the record after termination.
"""

from __future__ import annotations

import sys
import time

from . import dream_intervention as plan
from . import dream_intervention_isolate as isolation
from . import dream_intervention_stage as stage

d, need = plan.stock, plan.need


def _run(record, parent, full=None):
    record["step"] = "bootstrap"
    record["bootstrap"] = isolation.begin(parent)
    record["step"] = "driver"
    gpu = plan.driver.Driver()
    try:
        record["device"] = gpu.device
        record["step"] = "restrict"
        record["isolation"] = isolation.before_load(parent)
        record["step"] = "read"
        spec, rows = plan.source.inputs()
        weights = {
            k: plan.source.read(k + ".q4", spec["weights"][k]["sha"], d.BANK)
            for k in ("up", "gate")
        }
        cubes = {
            k: plan.source.read(k + ".cubin", row[1], 4 << 20)
            for k, row in plan.dispatch.SYMBOLS.items()
        }
        cubes["oracle"] = plan.source.read("oracle284.cubin", plan.driver.ORACLE)
        record["step"] = "load"
        stage.load(gpu, cubes)
        record["modules"] = gpu.inventory
        record["step"] = "allocate"
        staged, manifest = stage.stage(gpu, spec, rows, weights)
        if full is not None:
            challenge = full.prepare(gpu, manifest, rows)
        del weights, rows, cubes
        record["allocated_bytes"] = gpu.taken
        record["free_ready"] = gpu.free()
        record["step"] = "seal"
        record["isolation"]["seal"] = isolation.before_launch()
        if full is None:
            stage.evaluate(gpu, staged, record)
        else:
            full.evaluate(gpu, staged, challenge, record)
        record["free_end"] = gpu.free()
    finally:
        record["launches"] = gpu.launches
        gpu.close()
    record["step"] = "closed"


def main(nonce, parent):
    return _entry(nonce, parent, None)


def main_full(nonce, parent):
    """Require the additional projection bank before any device timing."""
    from . import dream_projection_oracle

    return _entry(nonce, parent, dream_projection_oracle)


def _entry(nonce, parent, full):
    record = {
        "schema": "ironmule.expert-windows/1",
        "nonce": plan.original.sha(nonce),
        "manifest": plan.MANIFEST,
        "symbols": plan.SYMBOLS,
        "steps": d.INNER,
        "rounds": d.ROUNDS,
        "g2": False,
        "service": False,
        "accepted": False,
    }
    if full is not None:
        record.update(
            schema=full.SCHEMA, projections=full.FULL, host_proof=full.EVIDENCE
        )
    start = time.monotonic_ns()
    try:
        _run(record, parent, full)
    except Exception as exc:  # noqa: BLE001 - record failure before exiting
        # The child never forwards the diagnostic, paths or driver text.
        record["error"] = type(exc).__name__
        record["detail"] = d.digest(str(exc).encode(errors="replace"))
        if isinstance(exc, RuntimeError) and str(exc).startswith("cu"):
            fields = str(exc).split()
            if (
                len(fields) == 4
                and fields[0] in plan.driver.FUNCTIONS
                and fields[-1].isdigit()
            ):
                record["driver_error"] = [fields[0], int(fields[-1])]
    record["wall_ns"] = time.monotonic_ns() - start
    raw = d.encode(record) + b"\n"
    need(len(raw) < 2 << 20, "excessive output")
    sys.stdout.buffer.write(raw)
    sys.stdout.buffer.flush()
    return int(record.get("step") != "closed" or "error" in record)
