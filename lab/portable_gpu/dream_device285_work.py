"""One bounded, isolated, standard-library-only SM86 measurement.

All launch and numerical decisions are deterministic. No network activity,
model loader, JIT, pickled inputs, credentials, writable files or promotion.
"""

import array
import json
import lzma
import math
import sys
import time
from pathlib import Path

from . import dream_device284 as d
from . import dream_device284_vectors as vectors
from . import dream_device285 as driver
from . import dream_device285_isolate as jail

SPEC = "5a74494c947ae3b1f88ffe7b2b68d1eee772146a8a14561efa214781df194fcd"
XZ = "fc91cfbc1a1b3ab955de8fe2785c78287955903280faa7812ea3e77207c2d69e"
PAIRS = "07c3e72033a0617ce89cf852da87b212e38b8ad523d099ddec3439f913df54fb"
SIZES = (3516256, 3534048, 3530656, 3530784, 3531040, 3531040)
need = d.need


def read(name, expected, limit=1 << 20):
    path = Path(name)
    need(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
        "unexpected file",
    )
    data = path.read_bytes()
    need(d.digest(data) == expected, "unbound data")
    return data


def images():
    buf = lzma.decompress(read("kernels.xz", XZ), memlimit=32 << 20)
    need(len(buf) == sum(SIZES), "kernel set")
    cubes = {}
    offset = 0
    for name, size in zip(d.ARMS, SIZES, strict=True):
        cubes[name] = buf[offset : offset + size]
        offset += size
    info = d.verify(read("images280.json", d.V280), cubes.__getitem__)
    cubes["oracle"] = read("oracle284.cubin", driver.ORACLE)
    info["oracle"] = d.signature(cubes["oracle"], "oracle_glu", [8, 8])
    return info, cubes


def inputs():
    spec = json.loads(read("vectors284.json", SPEC))
    need(spec["policy"] == d.POLICY, "wrong policy")
    payload = read("pairs284.bin", PAIRS)
    rows = []
    at = 0
    for i, record in enumerate(spec["panels"]):
        data, summary, _, table, dst = vectors.panel(
            i, spec["histograms"][i] if i < 8 else None
        )
        chosen = vectors.challenge(i, table, dst)
        slots = [slot for _, group in chosen for slot in group]
        end = at + len(slots) * 512 * 8
        pairs = payload[at:end]
        at = end
        need(
            all(record[k] == v for k, v in summary.items())
            and slots == record["slots"]
            and d.digest(pairs) == record["challenge"]
            and record["split_changes"] > 0,
            "wrong witness",
        )
        rows.append((data, pairs, slots))
    need(at == len(payload) and len(rows) == len(d.LENGTHS), "missing witnesses")
    return spec, rows


def stage(gpu, rows, weights):
    banks = tuple(gpu.allocation(role, weights[role]) for role in ("up", "gate"))
    result = []
    for i, (data, pairs, slots) in enumerate(rows):
        leases = tuple(gpu.allocation([i, k], raw) for k, raw in enumerate(data))
        size = d.LENGTHS[i] * 8 * 512 * 4
        dst = gpu.allocation([i, "out"], size)
        addresses = (*banks, *leases, dst)
        prepared = {a: gpu.build(a, d.LENGTHS[i], addresses) for a in d.ARMS}
        sample = gpu.allocation([i, "pairs"], pairs)
        small = gpu.allocation([i, "scalar"], len(pairs) // 2)
        oracle = gpu.build("oracle", len(slots), (sample, small))
        result.append((prepared, dst, size, oracle, small, slots))
    return result


def finite(buf, n):
    need(type(buf) is bytes and len(buf) == n and n % 4 == 0, "bad output length")
    values = array.array("f", buf)
    need(
        all(map(math.isfinite, values)) and min(values) < max(values),
        "invalid or constant output",
    )


def witness(buf, slots):
    return b"".join(buf[j * 2048 : (j + 1) * 2048] for j in slots)


def compare(item, buf, expected):
    if buf != expected:
        need(len(buf) == len(expected), "shape changed")
        differences = 0
        first = None
        for i, (x, y) in enumerate(
            zip(memoryview(buf).cast("I"), memoryview(expected).cast("I"), strict=True)
        ):
            if x != y:
                differences += 1
                if first is None:
                    first = i
        item["fault"] = {
            "first": first,
            "words": differences,
            "expected": d.digest(expected),
            "actual": d.digest(buf),
        }
        raise ValueError("bit mismatch")


def check_panel(gpu, row, record):
    prepared, dst, size, oracle, small, slots = row
    record["position"] = "oracle"
    _, expected = gpu.run(oracle, small, len(slots) * 2048, timed=False)
    finite(expected, len(slots) * 2048)
    record["reference"] = d.digest(expected)
    original = None
    warm = []
    record["warm"] = warm
    for arm in (*d.ARMS, "routed"):
        record["position"] = arm
        _, buf = gpu.run(prepared[arm], dst, size, timed=False)
        warm.append([arm, d.digest(buf)])
        if original is None:
            finite(buf, size)
            compare(record, witness(buf, slots), expected)
            original = buf
        else:
            compare(record, buf, original)
    record["position"] = "canaries"
    gpu.validate(False)
    record["position"] = "verified"
    return original


def timed_panel(gpu, row, i, record, original):
    prepared, dst, size, *_ = row
    need(record["position"] == "verified", "missing warmup")
    entries = []
    record["windows"] = entries
    for r, arm, order in d.blocks(i):
        block = [r, arm, order, []]
        entries.append(block)
        for j, letter in enumerate(order):
            name = arm if letter == "B" else "routed"
            record["position"] = [r, arm, order, j]
            start = time.monotonic_ns()
            ns, buf = gpu.run(prepared[name], dst, size, timed=True)
            wall = time.monotonic_ns() - start
            block[3].append([name, ns, wall, d.digest(buf)])
            compare(record, buf, original)
    record["position"] = "canaries"
    gpu.validate(False)
    record["position"] = "finished"


def evaluate(gpu, staged, doc):
    original = []
    panels = []
    doc["panels"] = panels
    doc["step"] = "untimed"
    gpu.validate(True)
    for i, row in enumerate(staged):
        panel = {"i": i}
        panels.append(panel)
        original.append(check_panel(gpu, row, panel))
    need(
        len({p["warm"][0][1] for p in panels}) == len(d.LENGTHS),
        "duplicate panel output",
    )
    gpu.validate(True)
    doc["step"] = "timed"
    order = d.rank(range(len(d.LENGTHS)), "panels")
    doc["order"] = order
    for i in order:
        timed_panel(gpu, staged[i], i, panels[i], original[i])
    gpu.validate(True)
    doc["step"] = "checked"


def run(doc):
    doc["step"] = "sandbox"
    doc["isolation"] = jail.start()
    doc["step"] = "inputs"
    info, cubes = images()
    spec, rows = inputs()
    weights = {
        k: read(k + ".q4", spec["weights"][k]["sha"], d.BANK) for k in ("up", "gate")
    }
    doc["step"] = "driver"
    gpu = driver.Driver()
    doc["device"] = gpu.device
    doc["modules"] = gpu.inventory
    try:
        for name, cube in cubes.items():
            doc["step"] = "load-" + name
            gpu.load(name, cube, info[name])
        need(
            len({p.value for p in gpu.functions.values()}) == 7
            and len({p.value for p in gpu.modules.values()}) == 7,
            "missing function",
        )
        doc["step"] = "stage"
        staged = stage(gpu, rows, weights)
        del weights, rows, cubes
        doc["allocated_bytes"] = gpu.taken
        doc["free_ready"] = gpu.free()
        doc["step"] = "seal"
        doc["isolation"]["seal"] = jail.seal()
        evaluate(gpu, staged, doc)
        doc["free_end"] = gpu.free()
    finally:
        doc["launches"] = gpu.launches
        gpu.close()
    doc["step"] = "closed"


def main(nonce):
    need(
        type(nonce) is str and len(nonce) == 64 and bytes.fromhex(nonce).hex() == nonce,
        "invalid binding",
    )
    doc = {
        "schema": "ironmule.sm86-windows/1",
        "nonce": nonce,
        "policy": d.POLICY,
        "spec": SPEC,
        "steps": d.INNER,
        "rounds": d.ROUNDS,
        "qualified": False,
        "service": False,
        "accepted": False,
    }
    start = time.monotonic_ns()
    try:
        run(doc)
    except Exception as exc:  # noqa: BLE001 - retain a redacted failure receipt
        # No arbitrary messages or paths from untrusted driver/OS diagnostics.
        doc["error"] = type(exc).__name__
        doc["detail"] = d.digest(str(exc).encode(errors="replace"))
        if isinstance(exc, RuntimeError) and str(exc).startswith("cu"):
            message = str(exc).split()
            if (
                len(message) == 4
                and message[0] in driver.FUNCTIONS
                and message[-1].isdigit()
            ):
                doc["driver_error"] = [message[0], int(message[-1])]
    doc["wall_ns"] = time.monotonic_ns() - start
    encoded = d.encode(doc)
    need(len(encoded) < 2 << 20, "unexpected output size")
    sys.stdout.buffer.write(encoded + b"\n")
    sys.stdout.buffer.flush()
    return int(doc["step"] != "closed" or "error" in doc)
