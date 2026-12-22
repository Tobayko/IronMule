"""Isolate the generated SM86 J=8 fused MMQ launch on synthetic routed tensors."""
from __future__ import annotations

import re
import statistics
import struct
import uuid
from io import BytesIO

import numpy as np

from ironmule import expert_layout
from ironmule._experience_store import DIGEST, encode, sha

from . import layout_lab as lab
from . import layout_oracle as oracle
from .route_fixture import EXPERTS

TILE, TOKENS, TOP_K = 8, 62, 8
SLOTS = TOKENS * TOP_K
COLUMNS = SLOTS // TILE + EXPERTS
ROWS, DEPTH = oracle.ROWS, oracle.DEPTH
CASES = 3
FRAME = CASES * SLOTS * ROWS * 4
SHARED = 40992
DUAL_SHARED = 43040


def cases():
    """Use full and ragged tiles, inactive experts and a live tile in the last strip."""
    tables = np.zeros((CASES, COLUMNS, 4), dtype="<i4")
    counts = ([TOKENS]*8, [1, 7, 8, 9] + [17]*27 + [12], list(range(1, 9)) + [11]*40 + [20])
    for trial, case in enumerate(counts):
        experts = sorted((37*i + 83*trial) % (EXPERTS - 1) for i in range(len(case) - 1)) + [EXPERTS - 1]
        start = 0
        for expert, count in zip(experts, case, strict=True):
            end = start + count
            while min(end, start + TILE) > (seam := (start + TILE - 1) // TILE) * TILE:
                high = min(end, start + TILE)
                tables[trial, seam] = expert, start, high, 0
                start = high
            tables[trial, SLOTS // TILE + expert] = expert, start, end, 0
            start = end
    return tables


def workers(service):
    """Reuse the pinned packing, poisoned output and graph-replay harness at J=8."""
    changes = (
        (b"Q4_K, 16, false", b"Q4_K, 8, false"),  # Both the launcher and its config.
        (b"slots = 2384", f"slots = {SLOTS}".encode()),
        (b"columns = 405", f"columns = {COLUMNS}".encode()),
        (b"<= 16 && !t.padding", b"<= 8 && !t.padding"),
        (b"298*sy, outputs, columns, 16", f"{TOKENS}*sy, outputs, columns, 8".encode()),
        (b"== 42048", f"== {SHARED}".encode()),
        (b"Three fixed 298-token shapes", b"Three fixed 62-token shapes"),
    )
    short = {}
    for key, body in service.items():
        for anchor, replacement in changes:
            if body.count(anchor) != (2 if anchor == changes[0][0] else 1):
                raise ValueError("unexpected short MMQ worker source")
            body = body.replace(anchor, replacement)
        if key == "candidate":
            anchor = b"static void evaluate("
            if body.count(anchor) != 1 or body.count(b"ironmule_layout_calls()") != 5:
                raise ValueError("unexpected short MMQ instrumentation")
            body = body.replace(b"ironmule_layout_calls()", b"short_launches()")
            body = body.replace(anchor, b"""static long long short_launches() {
    require(ironmule_layout_calls() == 0);
    return ironmule_short_mmq_calls();
}

""" + anchor)
        short[key] = body
    return short


def inputs(service):
    harness = workers(service)
    return {"fixture_sha256": sha(cases().tobytes()), "stock_worker_sha256": sha(harness["stock"]),
            "candidate_worker_sha256": sha(harness["candidate"])}


def expected(tables, *, tokens=TOKENS):
    """Evaluate the Q4_K and Q8_1 input formulas independently of native packing."""
    if type(tokens) is not int or not 1 <= tokens <= 128:
        raise ValueError("invalid short MMQ prompt size")
    slots = TOP_K * tokens
    columns = EXPERTS + tokens
    owners = np.full((CASES, slots), -1, dtype=np.int32)
    if tables.shape != (CASES, columns, 4):
        raise ValueError("wrong short MMQ fixture shape")
    for trial, table in enumerate(tables):
        for expert, low, high, padding in table:
            if (not 0 <= expert < EXPERTS or not 0 <= low <= high <= slots or high-low > TILE
                    or padding or np.any(owners[trial, low:high] != -1)):
                raise ValueError("invalid short MMQ expert ownership")
            owners[trial, low:high] = expert
    if (owners == -1).any():
        raise ValueError("incomplete short MMQ expert ownership")

    scale = (1 + np.arange(DEPTH)//32 % 3).astype(np.int16)
    y = oracle._mix(np.arange(CASES*slots*DEPTH, dtype=np.uint32)) % 127
    y = (y.astype(np.int16) - 63).reshape(-1, DEPTH)
    out = np.empty((CASES*slots, ROWS), dtype=np.float64)
    for expert in np.unique(owners):
        selected = np.flatnonzero(owners == expert)
        start = int(expert)*ROWS*DEPTH
        bits = oracle._mix(np.arange(start, start+ROWS*DEPTH, dtype=np.uint32)).astype(np.uint8).reshape(ROWS, DEPTH)
        rows = y[selected].astype(np.float32)
        # Integer dot products stay below 2**24, so all partial sums are exact.
        up = rows @ ((bits & 15) * scale - 8).astype(np.float32).T
        gate = rows @ ((bits >> 4) * scale - 8).astype(np.float32).T
        u, g = up.astype(np.float64) / 65536., gate.astype(np.float64) / 65536.
        out[selected] = u * g / (1 + np.exp(-g))
    return out.reshape(CASES, slots, ROWS)


def check_numerics(blobs, *, device):
    reference = expected(cases())
    wanted = {"host.f32", "device.f32"} if device else {"host.f32"}
    if set(blobs) != wanted or any(len(blob) != FRAME for blob in blobs.values()):
        raise ValueError("invalid short MMQ numerical frame")
    host = np.frombuffer(blobs["host.f32"], "<f4").reshape(reference.shape)
    if not np.allclose(host, reference, rtol=1e-6, atol=1e-8):
        raise ValueError("wrong short MMQ packed arithmetic")
    if device:
        output = np.frombuffer(blobs["device.f32"], "<f4").reshape(reference.shape)
        for i, rows in enumerate(output):
            ids = (37 * np.arange(SLOTS) + 97*i) % SLOTS
            if not np.isfinite(rows).all() or not np.allclose(rows[ids], reference[i], rtol=3e-5, atol=2e-7):
                raise ValueError("wrong short MMQ device value or destination")


def _medians(timings, name, bits, device, *, dual=False):
    if not device:
        if timings != []:
            raise ValueError("offline short MMQ run produced timings")
        return []
    grid = ([sum(1 for _ in expert_layout.coordinates(COLUMNS, bits)), 1]
            if name == "B" else [COLUMNS, 8])
    shared = DUAL_SHARED if dual and name == "B" else SHARED
    if type(timings) is not list or len(timings) != CASES:
        raise ValueError("missing short MMQ routing case")
    medians = []
    for row in timings:
        if encode(row["launch"]) != encode([*grid, 1, 32, 8, 1, shared]):
            raise ValueError("wrong captured short MMQ launch")
        values = row["us"]
        if (type(values) is not list or len(values) != oracle.REPEATS
                or any(type(x) not in (int, float) or not 0 < x < 1e9 for x in values)):
            raise ValueError("invalid short MMQ timing")
        medians.append(statistics.median(values))
    return medians


def receipt(result, bits, digests, *, device, dual=False):
    """Regrade the short graph launch, execution counters and both control orders."""
    binaries = result["build"]["binaries"]
    if (set(result) != {"build", "periods"} or set(binaries) != {"stock", "candidate"}
            or len(set(binaries.values())) != 2 or not all(DIGEST.fullmatch(v) for v in binaries.values())
            or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", result["build"]["nvcc"])):
        raise ValueError("invalid short MMQ build receipt")
    comparisons = []
    orders = oracle.ORDERS if device else (("A", "B"),)
    for period, order in zip(result["periods"], orders, strict=True):
        medians = [{} for _ in range(CASES)] if device else []
        for arm, name in zip(period, order, strict=True):
            counted = device and name == "B"
            keys = {"name", "timings", "outputs"} | ({"short_counts"} if counted else set())
            if set(arm) != keys or arm["name"] != name or arm["outputs"] != digests:
                raise ValueError("short MMQ control order or output digest differs")
            lab._check_counts({"layout_counts": arm["short_counts"]} if counted else {}, counted)
            values = _medians(arm["timings"], name, bits, device, dual=dual)
            for value, row in zip(values, medians, strict=True):
                row[name] = value
        if device:
            comparisons.append([{"medians_us": m, "relative_gain": 1 - m["B"] / min(m["A"], m["AA"])}
                                for m in medians])
    return {"host_values": CASES*SLOTS*ROWS, "device_evaluated": device, "comparisons": comparisons,
            "device_values_per_arm": CASES*SLOTS*ROWS if device else 0,
            "short_launches_per_candidate": CASES*(1 + 8 + oracle.REPEATS) if device else 0}


def _parse(raw, hardware):
    stream = BytesIO(raw)
    if hardware is not None:
        device = "GPU-" + str(uuid.UUID(bytes=oracle._exact(stream, 16)))
        if sha(device.encode()) != hardware["device_sha256"]:
            raise ValueError("different short MMQ device")
    host, device_values, timings = [], [], []
    size = SLOTS*ROWS*4
    for _ in range(CASES):
        host.append(oracle._exact(stream, size))
        if hardware is not None:
            launch = list(struct.unpack("<7I", oracle._exact(stream, 28)))
            us = list(struct.unpack(f"<{oracle.REPEATS}f", oracle._exact(stream, oracle.REPEATS*4)))
            timings.append({"launch": launch, "us": us})
            device_values.append(oracle._exact(stream, size))
    if stream.read(1):
        raise ValueError("unexpected short MMQ result bytes")
    blobs = {"host.f32": b"".join(host)}
    if hardware is not None:
        blobs["device.f32"] = b"".join(device_values)
    return timings, blobs


def experiment(work, headers, candidate, service, hardware, bits, *, dual=False):
    """Link and run the pinned worker in isolated processes with the service flags."""
    device = hardware is not None
    if device and hardware["cc"] != "8.6":
        raise ValueError("short MMQ probe requires one SM86 device")
    work.mkdir(mode=0o700)
    build = lab._build(work, headers, candidate, workers(service), instrumented=True)
    fixture = cases().tobytes()
    periods, reference = [], None
    for order in (oracle.ORDERS if device else (("A", "B"),)):
        arms = []
        for name in order:
            if device and lab.cuda_dream._hardware() != hardware:
                raise ValueError("changed short MMQ device")
            key = "candidate" if name == "B" else "stock"
            binary = work / key
            if sha(binary.read_bytes()) != build["binaries"][key]:
                raise ValueError("short MMQ worker replaced")
            raw = lab._run([binary, "--device" if device else "--host"], work, payload=fixture, device=device)
            arm = {"name": name}
            if device and name == "B":
                raw, arm["short_counts"] = lab._extract_counts(raw)
            timings, blobs = _parse(raw, hardware)
            _medians(timings, name, bits, device, dual=dual)
            if reference is not None and reference != blobs:
                raise ValueError("short MMQ stock and candidate output bits differ")
            reference = blobs
            arms.append({**arm, "timings": timings, "outputs": {k: sha(v) for k, v in blobs.items()}})
        periods.append(arms)
    return {"build": build, "periods": periods}, reference
