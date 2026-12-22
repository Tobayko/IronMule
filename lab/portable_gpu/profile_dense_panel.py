"""Isolate the profiled dense Q8_0 decode kernel at widths 2–4.

The CPU controller prepares a pinned build and nine independent reference
digests. The worker uses one process per arm, alternates the order of the
two proposals, and measures both control orders separately for each. Only
synthetic output bytes, device metadata and timing observations return.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path

if __package__:
    from .profile_panel_worker import ORDERS, hardware, require, sha
else:
    from profile_panel_worker import ORDERS, hardware, require, sha

MODES = ("warp-owner", "aligned-pair")
WIDTHS = (2, 3, 4)
SEEDS = (0, 1, 2)
BLOCKS = 3
COLUMNS, ROWS = 2048, 8192
LAUNCH = [4096, 1, 1, 32, 4, 1, 0]
TRACE = "b5e8fa52f0e04d220d8cf865bebefadde38bbaa5d6b24286dc9781ad9ebab8ff"
DESCRIPTORS = "ae2935bb11bf6fe5722597030551da2855caef131d4a50a28d6141c1ac72b913"
FRAME = struct.Struct("<16s7I41f")
CASES = tuple(f"{width}-{seed}" for width in WIDTHS for seed in SEEDS)


def _unique(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate evidence key")
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique)


def _binary(path, digest):
    require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= 16 << 20,
            "unsafe dense panel input")
    raw = path.read_bytes()
    require(sha(raw) == digest, "dense panel input changed")
    return raw


def _hex(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)


def _spec(raw):
    spec = _json(raw)
    require(spec["trace"] == TRACE and spec["descriptors"] == DESCRIPTORS
            and spec["dimensions"] == [COLUMNS, ROWS]
            and all(type(n) is int for n in spec["dimensions"])
            and set(spec["reference"]) == set(CASES)
            and set(spec["arms"]) == {"stock", *MODES}
            and _hex(spec["compilation"]), "wrong dense decode target")
    for group in (spec["arms"], spec["reference"]):
        require(all(_hex(v) for v in group.values()) and len(set(group.values())) == len(group),
                "duplicate executable or reference")
    return spec


def schedule():
    for block in range(BLOCKS):
        for width in WIDTHS:
            for seed in SEEDS:
                for mode in MODES[::(-1 if (width + seed + block) % 2 else 1)]:
                    for order in ORDERS:
                        for arm in order:
                            yield [block, width, seed, mode, list(order), arm]


def _timings(launch, values):
    require(launch == LAUNCH and all(type(v) is int for v in launch), "wrong dense MMVQ launch")
    require(type(values) is list and len(values) == 41 and
            all(type(t) in (float, int) and math.isfinite(t) and 0 < t < 1e9 for t in values),
            "invalid dense CUDA timings")
    return statistics.median(values)


def parse(raw, card, width, reference):
    require(len(raw) == FRAME.size + width * ROWS * 4, "incomplete dense result")
    uid, *rest = FRAME.unpack_from(raw)
    require(sha(("GPU-" + str(uuid.UUID(bytes=uid))).encode()) == card["device_sha256"],
            "dense kernel ran on a different GPU")
    _timings(rest[:7], rest[7:])
    output = raw[FRAME.size:]
    require(sha(output) == reference, "dense result differs from the independent CPU reference")
    return rest[:7], rest[7:], output


def run(pin):
    root = Path.cwd()
    spec = _spec(_binary(root / "dense.json", pin))
    card = hardware()
    env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES") if k in os.environ}
    env.update(HOME=str(root), TMPDIR=str(root), LC_ALL="C", CUDA_CACHE_DISABLE="1")
    rows, retained = [], {}
    for step in schedule():
        block, width, seed, mode, order, arm = step
        k = f"{width}-{seed}"
        name = mode if arm == "B" else "stock"
        binary = root / name
        _binary(binary, spec["arms"][name])
        if arm == order[0]:
            require(hardware() == card, "changed dense panel hardware")
        raw = subprocess.run([binary, "--device", str(width), str(seed)], env=env, check=True,
                             timeout=30, stdout=subprocess.PIPE).stdout
        launch, timings, output = parse(raw, card, width, spec["reference"][k])
        require(retained.setdefault(k, output) == output, "output differs across dense arms")
        rows.append(dict(step=step, launch=launch, us=timings, binary=spec["arms"][name], output=sha(output)))
        if arm == "AA" and seed == SEEDS[-1] and mode == MODES[(width + seed + block + 1) % 2] and order == list(ORDERS[-1]):
            print("finished rows", width, "block", block, flush=True)
    require(hardware() == card, "dense panel hardware changed")
    receipt = dict(build=pin, hardware=card, records=rows, serving_authorized=False)
    score(receipt, spec)
    with zipfile.ZipFile("panel.zip", "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("receipt.json", json.dumps(receipt, allow_nan=False, sort_keys=True))
        for key in CASES:
            z.writestr(key + ".f32", retained[key])


def score(receipt, spec):
    rows = receipt["records"]
    require(type(rows) is list and receipt["serving_authorized"] is False, "invalid dense receipt")
    cells = {mode: [] for mode in MODES}
    values = {}
    for step, row in zip(schedule(), rows, strict=True):
        block, width, seed, mode, order, arm = step
        name = mode if arm == "B" else "stock"
        require(json.dumps(row["step"]) == json.dumps(step) and row["binary"] == spec["arms"][name]
                and row["output"] == spec["reference"][f"{width}-{seed}"], "unbound dense measurement")
        values[arm] = _timings(row["launch"], row["us"])
        if arm == "AA":
            gain = 1 - values["B"] / min(values["A"], values["AA"])
            cells[mode].append(dict(block=block, width=width, seed=seed, order=order, **values, gain=gain))
            values.clear()
    result = {}
    for mode, comparisons in cells.items():
        gains = [c["gain"] for c in comparisons]
        per_width = [statistics.median(c["gain"] for c in comparisons if c["width"] == width) for width in WIDTHS]
        result[mode] = dict(wins=sum(x > 0 for x in gains), losses=sum(x < 0 for x in gains),
                            ties=gains.count(0), median=statistics.median(gains), worst=min(gains), best=max(gains),
                            by_width=per_width, eligible=min(gains) > 0 and min(per_width) > .02)
    eligible = [mode for mode in MODES if result[mode]["eligible"]]
    pick = max(eligible, key=lambda mode: (result[mode]["worst"], result[mode]["median"]), default=None)
    return dict(summary=result, comparisons=cells, isolated_pick=pick, serving_authorized=False, g2=False)


def verify(archive, digest, manifest, pin):
    """Check all launch records, host reference bytes, output rows and both control orders."""
    from . import profile_dense_oracle

    spec = _spec(_binary(Path(manifest), pin))
    archive = Path(archive)
    _binary(archive, digest)
    with zipfile.ZipFile(archive) as z:
        require(sorted(z.namelist()) == sorted(["receipt.json", *(k + ".f32" for k in CASES)])
                and z.getinfo("receipt.json").file_size < 1 << 20, "unexpected dense archive members")
        receipt = _json(z.read("receipt.json"))
        card = receipt["hardware"]
        require(receipt["build"] == pin and card["gpu"] == "NVIDIA RTX A6000" and card["cc"] == "8.6"
                and _hex(card["device_sha256"]) and card["driver"] and card["cpu"]
                and type(card["vram_mib"]) is int and card["vram_mib"] > 44000
                and set(card) == {"gpu", "cc", "device_sha256", "driver", "cpu", "vram_mib"},
                "unbound dense hardware")
        for width in WIDTHS:
            for seed in SEEDS:
                name = f"{width}-{seed}"
                require(z.getinfo(name + ".f32").file_size == width * ROWS * 4, "incorrect dense output size")
                output = z.read(name + ".f32")
                require(sha(output) == spec["reference"][name], "dense output corrupted")
                profile_dense_oracle.check(output, width, seed)
    return dict(build=pin, receipt=digest, hardware=card, **score(receipt, spec))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("expected pinned dense build digest")
    run(sys.argv[1])
