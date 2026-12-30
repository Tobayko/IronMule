"""Read-only import of all ten pinned three-pattern J8 panels, including V42.

The public stream is all original float32 clocks in receipt, width, block,
order, arm, pattern and replay order. No GPU identifier leaves the reader.
"""

import struct
from io import BytesIO
from statistics import median
from zipfile import ZipFile

import numpy as np

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_shape121 as geometry
from . import profile_trial as trial
from .dream_match import need

source = geometry.history.source
PREFIX = "e409c43a7287c903b577c9dd4d609ebb60244a50cc600eab63d11f33cdcb58f1"
TRAIN = trial.HISTORICAL[:3]
TEST = (
    trial.FOURTH,
    trial.PREVIOUS_DUAL[0],
    *trial.PREVIOUS_SHORT[::2],
    trial.PREVIOUS_WAKE[0],
    trial.PREVIOUS_BEFORE[0],
    PREFIX,
)
ALL = TRAIN + TEST
BUILDS = (
    "133ea314698638eee3ccb9eedd993247f380d0381059b3f1cbb6cc3f084b84d2",
    trial.BUILD,
    trial.PREFIX_BUILD,
)
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
CLOCK = struct.Struct("<41f")


def plan(receipt):
    need(receipt in ALL, "unknown receipt")
    return (
        0 if receipt in TRAIN else 2 if receipt == PREFIX else 1,
        geometry.ROWS if receipt == PREFIX else geometry.panel.LENGTHS,
    )


def schedule(receipt):
    build, widths = plan(receipt)
    for n in widths:
        modes = geometry.panel.profile_mmq.MODES if not build else ("fixed-k",) * 3
        for block, mode in enumerate(modes):
            for order, arms in enumerate(ORDERS):
                for arm in arms:
                    yield n, block, order, arm, mode


def fixture(spec, n):
    tables = [geometry.panel_table(n, c) for c in geometry.patterns(n)]
    raw = struct.pack("<I", n) + b"".join(
        struct.pack("<4i", *r) for table in tables for r in table
    )
    need(sha(raw) == spec["fixtures"][str(n)]["input"], "unmatched expert table")
    return np.array(tables, dtype="<i4")


def numerical(n, tables, raw):
    # Recompute the original isolated oracle once per unique output.
    expected = geometry.panel.short_oracle.expected(tables, tokens=n)
    need(len(raw) == 3 * n * 8 * 512 * 4, "truncated device result")
    for i, arr in enumerate(np.frombuffer(raw, "<f4").reshape(expected.shape)):
        ids = (37 * np.arange(8 * n) + 97 * i) % (8 * n)
        need(
            np.isfinite(arr).all()
            and np.allclose(arr[ids], expected[i], rtol=3e-5, atol=2e-7),
            "numerical or scatter error",
        )


def extract(paths, manifests):
    """Private, exact-source extraction. Never fit a model or read a live device."""
    need(set(paths) == set(ALL) and set(manifests) == set(BUILDS), "partial study")
    specs = [source.PARSE(source.pinned(manifests[k], k)) for k in BUILDS]
    devices = set()
    outputs = {}
    stream = bytearray()
    for receipt in ALL:
        build, widths = plan(receipt)
        spec = specs[build]
        data = source.pinned(paths[receipt], receipt, 32 << 20)
        with ZipFile(BytesIO(data)) as archive:
            wanted = {"receipt.json", *(f"{n}.f32" for n in widths)}
            need(
                len(archive.infolist()) == len(wanted)
                and set(archive.namelist()) == wanted
                and sum(v.file_size for v in archive.infolist()) < 64 << 20,
                "archive inventory",
            )
            doc = source.PARSE(archive.read("receipt.json"))
            hw = doc["hardware"]
            need(
                doc["build_sha256"] == BUILDS[build]
                and doc["serving_authorized"] is False
                and encode(doc["lengths"]) == encode(widths) == encode(spec["lengths"])
                and hw["gpu"] == "NVIDIA RTX A6000"
                and hw["cc"] == "8.6"
                and hw["vram_mib"] > 44000
                and hw["driver"]
                and hw["cpu"]
                and DIGEST.fullmatch(hw["device_sha256"])
                and hw["device_sha256"] not in devices,
                "identity or duplicate device",
            )
            devices.add(hw["device_sha256"])
            records = doc["observations"]
            need(set(records) == set(map(str, widths)), "missing width")
            for n in widths:
                tables = fixture(spec, n)
                tensor = archive.read(f"{n}.f32")
                digest = sha(tensor)
                if n not in outputs:
                    numerical(n, tables, tensor)
                    outputs[n] = digest
                need(outputs[n] == digest, "different output across studies")
            rows = (row for n in widths for row in records[str(n)])
            for (n, block, order, arm, mode), r in zip(
                schedule(receipt), rows, strict=True
            ):
                key = mode if arm == "B" else "stock"
                need(
                    r["arm"] == arm
                    and r["mode"] == mode
                    and len(r["timings"]) == 3
                    and r["output"] == outputs[n]
                    and r["binary"] == spec["arms"][key]["binary"]
                    and (
                        ("block" not in r)
                        if not build
                        else type(r["block"]) is int and r["block"] == block
                    ),
                    "receipt schedule or kernel",
                )
                for t in r["timings"]:
                    times = t["us"]
                    need(
                        encode(t["launch"]) == encode([n + 256, 8, 1, 32, 8, 1, 40992])
                        and len(times) == 41
                        and all(type(v) in (float, int) and 0 < v < 1e9 for v in times),
                        "invalid launch",
                    )
                    packed = CLOCK.pack(*times)
                    need(list(CLOCK.unpack(packed)) == times, "noncanonical clock")
                    stream.extend(packed)
    decode(stream)
    return bytes(stream)


def decode(stream):
    """Fail closed on reused timing series, even across different receipts."""
    seen = set()
    rows = []
    offset = 0
    for receipt in ALL:
        for n, block, order, arm, _ in schedule(receipt):
            times = []
            for _ in range(3):
                data = bytes(stream[offset : offset + CLOCK.size])
                need(
                    len(data) == CLOCK.size and data not in seen,
                    "missing or duplicate clock series",
                )
                seen.add(data)
                offset += CLOCK.size
                values = CLOCK.unpack(data)
                need(all(0 < v < 1e9 for v in values), "bad measurement")
                times.append(median(values))
            rows.append(
                {
                    "receipt": receipt,
                    "n": n,
                    "block": block,
                    "order": order,
                    "arm": arm,
                    "us": times,
                }
            )
    need(offset == len(stream), "extra measurement")
    return rows
