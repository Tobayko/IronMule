"""Private three-block J16 screen on a single, identified A6000.

The standalone command needs only the standard library and the adjacent
frame helpers. Verification rechecks the entire 298-row fixture with the
independent packed-arithmetic and scatter oracle.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import struct
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path

if __package__:
    from . import profile_panel_worker as frames
else:
    import profile_panel_worker as frames

MODE = "fixed-pair"
ARMS = ("stock", MODE)
BLOCKS = 3
CELLS = BLOCKS * len(frames.ORDERS) * 3
GRID = [405, 8, 1, 32, 8, 1, 42048]
SIZE = 2384 * 512 * 4
INPUT = "3720fa7528231bae9d16984176e3ec722d3a70f32c4fce0f3414664c1d203823"
HOST = "3757b299f2cfd7dbfed918b19338a15ec28d87bf9b465ba3f9c1a2fd42b114eb"
CODES = {
    "stock": "b7b3c5daea975d5d3039b57d412684af7f3b8b5b46b8212756ad1b7b25f70cb6",
    MODE: "a0d99457e8d7c0e72e21b3d06731099b89e3fdc395fac1ece752e9f8045d70d3",
}


def _schedule():
    for block in range(BLOCKS):
        for order in frames.ORDERS:
            for arm in order:
                yield block, order, arm, MODE if arm == "B" else "stock"


def _inputs(root, pin):
    spec = json.loads(frames.checked(root / "panel.json", pin))
    if (spec["lengths"] != [298] or type(spec["lengths"][0]) is not int
            or spec["fixtures"] != {"298": {"input": INPUT, "host": HOST}}
            or set(spec["arms"]) != set(ARMS)
            or len({spec["arms"][arm]["binary"] for arm in ARMS}) != 2
            or any(spec["arms"][arm]["device_code"] != CODES[arm] for arm in ARMS)):
        raise ValueError("unbound paired MMQ build")
    for key in ARMS:
        frames.checked(root / key, spec["arms"][key]["binary"])
    return spec, frames.checked(root / "298.bin", INPUT)


def _host(root):
    path = root / "298.host"
    # The long oracle has 14,647,296 bytes, larger than the binary input limit.
    frames.require(path.is_file() and not path.is_symlink() and path.stat().st_size == 3 * SIZE,
                   "unsafe paired host frame")
    raw = path.read_bytes()
    frames.require(frames.sha(raw) == HOST, "changed paired host frame")
    return raw


def _median(pattern):
    dims, us = pattern["launch"], pattern["us"]
    if (dims != GRID or any(type(d) is not int for d in dims)
            or type(us) is not list or len(us) != 41
            or any(type(t) not in (int, float) or not 0 < t < 1e9 for t in us)):
        raise ValueError("invalid paired grid or CUDA time")
    return statistics.median(us)


def parse(raw, device_hash, host_hash):
    """The J16 graph has 405 column blocks and 42,048 shared bytes."""
    frames.require(len(raw) == 16 + 3 * (2 * SIZE + 192), "incomplete paired MMQ frame")
    uid = "GPU-" + str(uuid.UUID(bytes=raw[:16]))
    frames.require(frames.sha(uid.encode()) == device_hash, "different device")
    host, device, timing = [], [], []
    offset = 16
    for _ in range(3):
        host.append(raw[offset:offset + SIZE])
        offset += SIZE
        pattern = {"launch": list(struct.unpack_from("<7I", raw, offset)),
                   "us": list(struct.unpack_from("<41f", raw, offset + 28))}
        _median(pattern)
        timing.append(pattern)
        offset += 192
        device.append(raw[offset:offset + SIZE])
        offset += SIZE
    scalar = b"".join(host)
    frames.require(frames.sha(scalar) == host_hash, "changed paired scalar reference")
    return timing, scalar, b"".join(device)


def run(pin):
    root = Path.cwd()
    spec, data = _inputs(root, pin)
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES") if k in os.environ}
    env.update(HOME=str(root), TMPDIR=str(root), LC_ALL="C", CUDA_CACHE_DISABLE="1")
    card = frames.hardware()
    records = []
    receipt = {"build_sha256": pin, "hardware": card, "lengths": [298], "observations": {"298": records},
                   "serving_authorized": False}
    ref = None
    with zipfile.ZipFile(root / "panel.zip", "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for block, _, arm, key in _schedule():
            binary = root / key
            digest = spec["arms"][key]["binary"]
            frames.checked(binary, digest)
            frames.require(frames.hardware() == card, "changed hardware")
            raw = subprocess.run([binary, "--device"], input=data, stdout=subprocess.PIPE,
                                 check=True, timeout=60, env=env).stdout
            timings, scalar, values = parse(raw, card["device_sha256"], HOST)
            if ref is None:
                frames.require(arm == "A" and key == "stock", "missing stock reference")
                if not (root / "298.host").exists():
                    with (root / "298.host").open("xb") as out:
                        out.write(scalar)
                frames.require(_host(root) == scalar, "unexpected host values")
                ref = values
                archive.writestr("298.f32", values)
            frames.require(values == ref, "different paired device values")
            records.append({"block": block, "mode": MODE, "arm": arm, "binary": digest,
                                "output": frames.sha(values), "timings": timings})
        frames.require(frames.hardware() == card, "changed hardware")
        score(298, records, spec, frames.sha(ref))
        archive.writestr("receipt.json", json.dumps(receipt, sort_keys=True, allow_nan=False))
    print("finished rows", 298, flush=True)


def score(n, records, spec, digest):
    """Compare each separate pattern to its faster control in both orders."""
    if type(n) is not int or n != 298 or type(records) is not list:
        raise ValueError("invalid paired panel")
    comparisons, seen, times = [], set(), {}
    for (block, order, arm, key), row in zip(_schedule(), records, strict=True):
        if (type(row["block"]) is not int or row["block"] != block or row["mode"] != MODE
                or row["arm"] != arm or row["binary"] != spec["arms"][key]["binary"]
                or row["output"] != digest or type(row["timings"]) is not list or len(row["timings"]) != 3):
            raise ValueError("paired kernel, block, order or output mismatch")
        times[arm] = [_median(pattern) for pattern in row["timings"]]
        fingerprint = tuple(tuple(t["us"]) for t in row["timings"])
        if fingerprint in seen:
            raise ValueError("reused paired timing frame")
        seen.add(fingerprint)
        if arm == "AA":
            for case, (a, b, aa) in enumerate(zip(times["A"], times["B"], times["AA"], strict=True)):
                comparisons.append({"rows": n, "block": block, "order": list(order), "case": case, "A": a, "B": b, "AA": aa,
                                        "gain": 1 - b / min(a, aa)})
            times.clear()
    return {MODE: comparisons}


def rank(results):
    if set(results) != {298} or set(results[298]) != {MODE}:
        raise ValueError("incomplete paired MMQ panel")
    gains = [item["gain"] for item in results[298][MODE]]
    if len(gains) != CELLS or not all(math.isfinite(g) for g in gains):
        raise ValueError("invalid paired MMQ comparisons")
    summary = {"wins": sum(g > 0 for g in gains), "ties": gains.count(0), "losses": sum(g < 0 for g in gains),
                   "worst": min(gains), "median": statistics.median(gains), "best": max(gains)}
    return {"summary": {MODE: summary}, "isolated_pick": MODE if min(gains) > 0 else None,
                "serving_authorized": False, "g2": False}


def verify(archive, digest, root, *, spec_digest):
    import numpy as np

    from ironmule import expert_layout
    from ironmule._experience_store import DIGEST

    from . import layout_oracle, profile_pair, profile_panel

    archive, root = Path(archive), Path(root)
    spec, frame = _inputs(root, spec_digest)
    if (archive.is_symlink() or not archive.is_file() or archive.stat().st_size > 32 << 20
            or frames.sha(archive.read_bytes()) != digest or spec["capture"] != profile_panel.CAPTURE
            or spec["worker"] != frames.sha(profile_pair.worker())
            or spec["fixed_worker"] != frames.sha(profile_pair.worker(MODE))
            or spec["arms"]["stock"]["header"] != expert_layout.PIN
            or spec["arms"][MODE]["header"] != profile_pair.HEADER):
        raise ValueError("unbound paired MMQ build or receipt")
    with zipfile.ZipFile(archive) as z:
        if (sorted(z.namelist()) != ["298.f32", "receipt.json"]
                or z.getinfo("298.f32").file_size != 3 * SIZE or z.getinfo("receipt.json").file_size > 1 << 20):
            raise ValueError("unexpected paired MMQ archive")
        data = json.loads(z.read("receipt.json"))
        card = data["hardware"]
        if (set(card) != {"gpu", "cc", "driver", "cpu", "device_sha256", "vram_mib"}
                or card["gpu"] != "NVIDIA RTX A6000" or card["cc"] != "8.6"
                or type(card["vram_mib"]) is not int or card["vram_mib"] <= 44000
                or not DIGEST.fullmatch(card["device_sha256"]) or not card["driver"] or not card["cpu"]
                or data["lengths"] != [298] or type(data["lengths"][0]) is not int
                or data["build_sha256"] != spec_digest or set(data["observations"]) != {"298"}
                or data["serving_authorized"] is not False):
            raise ValueError("paired device or protocol mismatch")
        device = z.read("298.f32")
    records = data["observations"]["298"]
    results = {298: score(298, records, spec, frames.sha(device))}
    # All arms keep the native grid. Never use the remapped layout's geometry.
    for record in records:
        layout_oracle.arm_medians(record["timings"], "A", None, True)
    tables = np.frombuffer(frame, dtype="<i4").reshape(3, 405, 4)
    reference = layout_oracle.expected(tables)
    layout_oracle.check_numerics({"host.f32": _host(root), "device.f32": device}, reference, device=True)
    return dict(hardware=card, build=spec_digest, receipt=digest, comparisons=results, **rank(results))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("expected pinned paired MMQ build digest")
    run(sys.argv[1])
