"""Independent CPU arithmetic and dispatch checks for the fused SM86 laboratory."""
from __future__ import annotations

import statistics
import struct
import uuid
from io import BytesIO

import numpy as np

from ironmule import expert_layout
from ironmule._experience_store import encode, sha

from .route_fixture import SLOTS, reconstruct

ROWS, DEPTH = 512, 2048
REPEATS = 41
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
SHARED = 42048
DUAL_SHARED = 45120


def cases(data):
    """Reconstruct every routing pattern before trusting its locality score."""
    holds = []
    for key in ("train", "holdout"):
        for n, (rows, columns) in enumerate(data[key]):
            if type(rows) is not int or rows != 8:
                raise ValueError("expected eight row tiles")
            table = reconstruct(columns)
            if key == "holdout":
                holds.append((sum(e is not None for e in columns), n, table))
    holds.sort()
    if len({count for count, _, _ in holds}) < 3:
        raise ValueError("insufficient routing diversity")
    chosen = holds[0], holds[len(holds)//2], holds[-1]
    if len({count for count, _, _ in chosen}) != 3:
        raise ValueError("repeated routing stratum")
    labels = [{"active": count, "index": n} for count, n, _ in chosen]
    return labels, np.array([table for _, _, table in chosen], dtype="<i4")


def _mix(x):
    x = np.asarray(x, dtype=np.uint32)
    x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
    x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
    return x ^ (x >> 16)


def expected(tables):
    """Direct mathematical inputs, without decoding the native packed structures."""
    k = np.arange(DEPTH, dtype=np.uint32)
    scale = (1 + k//32 % 3).astype(np.int16)
    x = _mix(np.arange(3*SLOTS*DEPTH, dtype=np.uint32))
    y = ((x % 127).astype(np.int16) - 63).reshape(3*SLOTS, DEPTH)
    owners = np.full((3, SLOTS), -1, dtype=np.int32)
    for trial, table in enumerate(tables):
        for e, lo, hi, padding in table:
            if (not 0 <= e < 256 or not 0 <= lo <= hi <= SLOTS or hi - lo > 16
                    or padding or np.any(owners[trial, lo:hi] != -1)):
                raise ValueError("invalid expert ownership")
            owners[trial, lo:hi] = e
    if (owners == -1).any():
        raise ValueError("incomplete expert ownership")
    out = np.empty((3*SLOTS, ROWS), dtype=np.float64)
    for expert in np.unique(owners):
        selected = np.flatnonzero(owners == expert)
        start = int(expert)*ROWS*DEPTH
        bits = _mix(np.arange(start, start+ROWS*DEPTH, dtype=np.uint32)).astype(np.uint8).reshape(ROWS, DEPTH)
        # The worst possible absolute sum is 2048*37*63 < 2**24. All integer
        # products and partial sums are exact in float32 regardless of reduction order.
        inputs = y[selected].astype(np.float32)
        up = inputs @ ((bits & 15) * scale - 8).astype(np.float32).T
        gate = inputs @ ((bits >> 4) * scale - 8).astype(np.float32).T
        u, g = up.astype(np.float64) / 65536., gate.astype(np.float64) / 65536.
        out[selected] = u * g / (1. + np.exp(-g))
    return out.reshape(3, SLOTS, ROWS)


def _exact(stream, count):
    raw = stream.read(count)
    if len(raw) != count:
        raise ValueError("truncated native result")
    return raw


def parse(raw, hardware):
    """Strip the device UUID immediately. Save only its verified digest."""
    stream = BytesIO(raw)
    timings, host, outputs = [], [], []
    if hardware:
        device = "GPU-" + str(uuid.UUID(bytes=_exact(stream, 16)))
        if sha(device.encode()) != hardware["device_sha256"]:
            raise ValueError("different device")
    for _ in range(3):
        host.append(_exact(stream, SLOTS*ROWS*4))
        if hardware:
            grid = list(struct.unpack("<7I", _exact(stream, 28)))
            us = list(struct.unpack(f"<{REPEATS}f", _exact(stream, REPEATS*4)))
            timings.append({"launch": grid, "us": us})
            outputs.append(_exact(stream, SLOTS*ROWS*4))
    if stream.read(1):
        raise ValueError("unexpected native result bytes")
    blobs = {"host.f32": b"".join(host)}
    if hardware:
        blobs["device.f32"] = b"".join(outputs)
    return timings, blobs


def check_numerics(blobs, reference, device):
    """Check scalar CPU arithmetic and every GPU lane in scattered order."""
    wanted = {"host.f32", "device.f32"} if device else {"host.f32"}
    if set(blobs) != wanted:
        raise ValueError("missing or unexpected output")
    host = np.frombuffer(blobs["host.f32"], "<f4").reshape(reference.shape)
    if not np.allclose(host, reference, rtol=1e-6, atol=1e-8):
        raise ValueError("packed scalar arithmetic differs from mathematical inputs")
    if device:
        full = np.frombuffer(blobs["device.f32"], "<f4").reshape(3, SLOTS, ROWS)
        if not np.isfinite(full).all():
            raise ValueError("unwritten or nonfinite GPU result")
        for i, values in enumerate(full):
            ids = (37 * np.arange(SLOTS) + 97*i) % SLOTS
            if not np.allclose(values[ids], reference[i], rtol=3e-5, atol=2e-7):
                raise ValueError("incorrect GPU result or destination")


def arm_medians(timings, name, bits, device, *, dual=False):
    """Reject a silent dispatch fallback before spending time on a further arm."""
    if not device:
        if timings != []:
            raise ValueError("offline link produced hardware timing")
        return []
    grid = [sum(1 for _ in expert_layout.coordinates(405, bits)), 1] if name == "B" else [405, 8]
    shared = DUAL_SHARED if dual and name == "B" else SHARED
    medians = []
    if type(timings) is not list or len(timings) != 3:
        raise ValueError("missing routing stratum")
    for timing in timings:
        if encode(timing["launch"]) != encode([*grid, 1, 32, 8, 1, shared]):
            raise ValueError("wrong captured launch")
        values = timing["us"]
        if (type(values) is not list or len(values) != REPEATS
                or any(type(x) not in (float, int) or not 0 < x < 1e9 for x in values)):
            raise ValueError("invalid GPU timings")
        medians.append(statistics.median(values))
    return medians


def comparisons(periods, bits, digests, device, *, dual=False):
    """Recompute controls for each workload. A successful replay grants no authority."""
    summary = []
    orders = ORDERS if device else (("A", "B"),)
    for period, order in zip(periods, orders, strict=True):
        medians = [{}, {}, {}] if device else []
        for arm, name in zip(period, order, strict=True):
            if arm["name"] != name or arm["outputs"] != digests:
                raise ValueError("arm order or output digest differs")
            values = arm_medians(arm["timings"], name, bits, device, dual=dual)
            for value, row in zip(values, medians, strict=True):
                row[name] = value
        if device:
            summary.append([{"medians_us": m, "relative_gain": 1 - m["B"] / min(m["A"], m["AA"])}
                            for m in medians])
    return {"host_values": 3*SLOTS*ROWS, "device_evaluated": device,
            "device_values_per_arm": 3*SLOTS*ROWS if device else 0, "comparisons": summary,
            "serving_authorized": False}
