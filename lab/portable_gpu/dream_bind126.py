"""Decode the V125 witness, independently recompute the expert and scatter maps."""

from pathlib import Path

import numpy as np

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_capture125 as source
from .dream_match import need

routes = source.routes
VERSION = "route-call-126"
MAGIC = 0x494D007D
LAYERS = routes.LAYERS
UNIT = "45317bf5bc57cbb77f46e3daa2d2dae6840ef7637dd096a07650a3b5eb6ed631"


def ticket(scope, label, ordinal, ref):
    need(
        type(ordinal) is int
        and 0 <= ordinal < len(ref["full_shapes"])
        and isinstance(scope, str)
        and DIGEST.fullmatch(scope),
        "ticket identity",
    )
    f = ref["full_shapes"][ordinal]
    need(f["prompt"] > 0 and not f["decode"], "non-prefill ticket")
    return sha(
        encode([VERSION, scope, label, ordinal, ref["prompt_sha256"], ref["width"], f])
    )


def words(n, width):
    return 16 + routes._words(n, width) + 16 * n


def unpack(raw, n, width, key):
    """Check all four views of the map, including the original strided picks."""
    size = 8 * n
    length = words(n, width)
    tiles = (length - 16 - 3 * size) // 4
    need(
        type(raw) is bytes
        and len(raw) == LAYERS * length * 4
        and type(key) is str
        and DIGEST.fullmatch(key),
        "packet size or key",
    )
    cells = np.frombuffer(raw, "<i4").reshape(LAYERS, length)
    for i, line in enumerate(cells):
        stride = int(line[4])
        need(
            8 <= stride <= 4096
            and line[:8].tolist() == [MAGIC, i, n, width, stride, tiles, size, length]
            and line[8:16].tobytes() == bytes.fromhex(key),
            "stale or foreign slot",
        )
    pos = 16 + 4 * tiles
    table = cells[:, 16:pos].reshape(LAYERS, tiles, 4)
    dst = cells[:, pos : pos + size]
    inv = cells[:, pos + size : pos + 2 * size]
    picks = cells[:, pos + 2 * size :].reshape(LAYERS, n, 8)
    need(
        picks.min() >= 0
        and picks.max() < 256
        and np.all(np.diff(np.sort(picks, axis=-1), axis=-1) > 0),
        "not eight distinct experts",
    )
    expected = picks.reshape(LAYERS, size)
    order = np.argsort(expected, kind="stable", axis=1)
    need(np.array_equal(dst, order), "destination rank")
    need(
        np.all(np.take_along_axis(inv, order, axis=1) == np.arange(size)),
        "changed inverse",
    )
    routes._validate(table, dst, n, width)
    out = []
    for i, (packet, entries, selected) in enumerate(
        zip(cells, table, expected, strict=True)
    ):
        counts = np.bincount(selected, minlength=256)
        ends = entries[-256:, 2]
        need(np.array_equal(ends, np.cumsum(counts)), "expert boundary")
        active = int(np.count_nonzero(entries[:, 2] - entries[:, 1]))
        need(active == int(((counts + width - 1) // width).sum()), "active tiles")
        out.append(
            {
                "slot": i,
                "packet": sha(packet.tobytes()),
                "routing": sha(selected.tobytes()),
                "busy": int(np.count_nonzero(counts)),
                "active": active,
                "max_rows": int(counts.max()),
                "hist": sha(counts.astype("<i4").tobytes()),
            }
        )
    return out


def identity(hardware, binary, challenge, *, kind):
    need(
        type(challenge) is str
        and DIGEST.fullmatch(challenge)
        and challenge != "0" * 64
        and kind in ("simulation", "diagnostic"),
        "challenge or kind",
    )
    # Capture requires an identity supplied externally, never learned from a receipt.
    need(
        set(hardware)
        == {"gpu", "cc", "device_sha256", "driver", "vram_mib", "cpu", "arch"}
        and hardware["gpu"] == "NVIDIA RTX A6000"
        and hardware["cc"] == "8.6"
        and type(hardware["vram_mib"]) is int
        and hardware["vram_mib"] >= 44000
        and DIGEST.fullmatch(hardware["device_sha256"])
        and all(
            type(hardware[k]) is str and hardware[k].strip()
            for k in ("driver", "cpu", "arch")
        ),
        "unverified device",
    )
    need(
        {"backend/CUDA", "llama_backend_init", "ggml_init", "ggml_backend_reg_count"}
        <= set(binary)
        and all(type(v) is str and DIGEST.fullmatch(v) for v in binary.values()),
        "unverified objects",
    )
    files = (
        "dream_bind126.py",
        "dream_trace126.py",
        "dream_device127.py",
        "dream_join127.py",
        "dream_capture125.py",
        "dream_capture125.cuh",
        "profile_routes.py",
        "kernel_profile.py",
    )
    implementation = {k: sha(Path(__file__).with_name(k).read_bytes()) for k in files}
    need(implementation["dream_capture125.cuh"] == source.PIN, "unverified CUDA header")
    return {
        "protocol": VERSION,
        "challenge": challenge,
        "kind": kind,
        "hardware": hardware,
        "binary": binary,
        "model": routes.paired_watch.MODEL_SHA256,
        "reference": routes.REFERENCE,
        "unit": UNIT,
        "graphs_disabled": True,
        "serving_authorized": False,
        "performance_evidence": False,
        "implementation": implementation,
    }
