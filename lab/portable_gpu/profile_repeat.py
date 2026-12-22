"""Measure one new SM86 specialization in three full, independent blocks.

The device entry point uses only the standard library and the pinned frame
reader. The controller checks all the raw frames and the CPU oracle again.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path

if __package__:
    from . import profile_panel_worker as frames
else:
    import profile_panel_worker as frames

MODE = "fixed-k"
ARMS = ("stock", MODE)
BLOCKS = 3
CELLS = BLOCKS * len(frames.ORDERS) * 3 * 10


def _schedule():
    for block in range(BLOCKS):
        for order in frames.ORDERS:
            for arm in order:
                yield block, order, arm, MODE if arm == "B" else "stock"


def run(pin):
    """Run on a dedicated A6000 with an independently pinned bundle."""
    root = Path.cwd()
    spec = json.loads(frames.checked(root / "panel.json", pin))
    frames.require(set(spec["arms"]) == set(ARMS) and len(spec["lengths"]) == 10, "bad build")
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES") if k in os.environ}
    env.update(HOME=str(root), TMPDIR=str(root), LC_ALL="C", CUDA_CACHE_DISABLE="1")
    card = frames.hardware()
    receipt = dict(build_sha256=pin, hardware=card, lengths=spec["lengths"], observations={}, serving_authorized=False)
    with zipfile.ZipFile(root / "panel.zip", "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for n in spec["lengths"]:
            frames.require(type(n) is int and 26 <= n <= 110 and str(n) not in receipt["observations"], "bad size")
            fixture = spec["fixtures"][str(n)]
            data = frames.checked(root / f"{n}.bin", fixture["input"])
            ref, records = None, []
            for block, _, arm, key in _schedule():
                binary = root / key
                digest = spec["arms"][key]["binary"]
                frames.checked(binary, digest)
                frames.require(frames.hardware() == card, "changed hardware")
                raw = subprocess.run([binary, "--device"], input=data, stdout=subprocess.PIPE,
                                     check=True, timeout=60, env=env).stdout
                timings, values = frames.parse(raw, n, card["device_sha256"], fixture["host"])
                if ref is None:
                    ref = values
                    archive.writestr(f"{n}.f32", values)
                frames.require(values == ref, "different device values")
                records.append(dict(block=block, mode=MODE, arm=arm, binary=digest,
                                    output=frames.sha(values), timings=timings))
            receipt["observations"][str(n)] = records
            print("finished rows", n, flush=True)
        frames.require(frames.hardware() == card, "changed hardware")
        archive.writestr("receipt.json", json.dumps(receipt, sort_keys=True, allow_nan=False))


def score(n, records, spec, digest):
    """Preserve every control and reject incomplete, reused or mislabelled timing blocks."""
    if type(records) is not list:
        raise ValueError("invalid fixed panel")
    comparisons, times, seen = [], {}, set()
    for (block, order, arm, key), row in zip(_schedule(), records, strict=True):
        if (type(row["block"]) is not int or row["block"] != block or row["mode"] != MODE
                or row["arm"] != arm or row["binary"] != spec["arms"][key]["binary"]
                or row["output"] != digest or len(row["timings"]) != 3):
            raise ValueError("fixed kernel, block, order or output mismatch")
        times[arm] = []
        for pattern in row["timings"]:
            us = pattern["us"]
            dims = pattern["launch"]
            if (dims != [256 + n, 8, 1, 32, 8, 1, 40992] or any(type(x) is not int for x in dims)
                    or type(us) is not list or len(us) != 41
                    or any(type(t) not in (int, float) or not 0 < t < 1e9 for t in us)):
                raise ValueError("invalid grid or CUDA time")
            times[arm].append(statistics.median(us))
        fingerprint = tuple(tuple(t["us"]) for t in row["timings"])
        if fingerprint in seen:
            raise ValueError("reused MMQ timing frame")
        seen.add(fingerprint)
        if arm == "AA":
            for case, (a, b, aa) in enumerate(zip(times["A"], times["B"], times["AA"], strict=True)):
                comparisons.append(dict(rows=n, block=block, order=list(order), case=case, A=a, B=b, AA=aa,
                                        gain=1 - b / min(a, aa)))
            times.clear()
    return {MODE: comparisons}


def rank(results):
    from . import profile_panel

    if set(results) != set(profile_panel.LENGTHS):
        raise ValueError("incomplete fixed panel")
    gains = []
    for n in profile_panel.LENGTHS:
        cells = results[n][MODE]
        if len(cells) != BLOCKS * 6:
            raise ValueError("incomplete fixed comparisons")
        gains.extend(item["gain"] for item in cells)
    if len(gains) != CELLS or not all(math.isfinite(g) for g in gains):
        raise ValueError("invalid fixed gains")
    summary = dict(wins=sum(g > 0 for g in gains), ties=gains.count(0), losses=sum(g < 0 for g in gains),
                   worst=min(gains), median=statistics.median(gains), best=max(gains))
    return dict(summary={MODE: summary}, isolated_pick=MODE if min(gains) > 0 else None,
                serving_authorized=False, g2=False)


def verify(archive, digest, root, *, spec_digest):
    from ironmule._experience_store import DIGEST, sha

    from . import profile_fixed, profile_panel

    spec = json.loads(frames.checked(root / "panel.json", spec_digest))
    if (archive.is_symlink() or archive.stat().st_size > 32 << 20 or sha(archive.read_bytes()) != digest
            or spec["lengths"] != list(profile_panel.LENGTHS) or spec["capture"] != profile_panel.CAPTURE
            or spec["worker"] != sha(profile_panel.worker()) or spec["fixed_worker"] != sha(profile_fixed.worker(MODE))
            or set(spec["arms"]) != set(ARMS) or len({spec["arms"][a]["device_code"] for a in ARMS}) != 2):
        raise ValueError("unbound fixed build or receipt")
    for name in ARMS:
        frames.checked(root / name, spec["arms"][name]["binary"])
    results = {}
    with zipfile.ZipFile(archive) as z:
        if (sorted(z.namelist()) != sorted(["receipt.json", *[f"{n}.f32" for n in profile_panel.LENGTHS]])
                or any(info.file_size > 6_000_000 for info in z.infolist())):
            raise ValueError("unexpected fixed archive")
        data = json.loads(z.read("receipt.json"))
        card = data["hardware"]
        if (card["gpu"] != "NVIDIA RTX A6000" or card["cc"] != "8.6" or card["vram_mib"] <= 44000
                or not DIGEST.fullmatch(card["device_sha256"]) or not card["driver"]
                or data["lengths"] != spec["lengths"] or data["build_sha256"] != spec_digest
                or set(data["observations"]) != set(map(str, profile_panel.LENGTHS))
                or data["serving_authorized"] is not False):
            raise ValueError("fixed device or protocol mismatch")
        for n in profile_panel.LENGTHS:
            host, device = (root / f"{n}.host").read_bytes(), z.read(f"{n}.f32")
            if spec["fixtures"][str(n)] != {"input": sha(profile_panel.payload(n)), "host": sha(host)}:
                raise ValueError("fixed fixture changed")
            profile_panel.numerical(n, host, device)
            results[n] = score(n, data["observations"][str(n)], spec, sha(device))
    return dict(hardware=card, build=spec_digest, receipt=digest, comparisons=results, **rank(results))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("expected pinned panel digest")
    run(sys.argv[1])
