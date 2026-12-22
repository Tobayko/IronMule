"""One private, offline-built SM86 panel. Run inside the dedicated test worker.

The trusted controller supplies the out-of-band build digest, an empty work
directory and three pinned standalone binaries. Each trial is a fresh process.
Only synthetic device output, timing frames and hardware fingerprints return.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path

MODES = ("share-first-k", "direct-writeback")
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hardware():
    query = "name,uuid,compute_cap,driver_version,memory.total"
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    require(len(raw.splitlines()) == 1, "wrong GPU count")
    gpu, uid, cc, driver, mib = (s.strip() for s in raw.split(","))
    require(
        gpu == "NVIDIA RTX A6000" and cc == "8.6" and int(mib) > 44000 and driver,
        "wrong GPU",
    )
    require("GPU-" + str(uuid.UUID(uid[4:])) == uid, "wrong UUID")
    cpu = next(
        s.split(":", 1)[1].strip()
        for s in Path("/proc/cpuinfo").read_text().splitlines()
        if s.startswith("model name")
    )
    return {
        "gpu": gpu,
        "cc": cc,
        "device_sha256": sha(uid.encode()),
        "cpu": cpu,
        "driver": driver,
        "vram_mib": int(mib),
    }


def parse(raw, n, device_hash, host_hash):
    size = 8 * n * 512 * 4
    require(len(raw) == 16 + 3 * (size * 2 + 192), "incomplete frame")
    uid = "GPU-" + str(uuid.UUID(bytes=raw[:16]))
    require(sha(uid.encode()) == device_hash, "device identity mismatch")
    host, device, timing = [], [], []
    offset = 16
    for _ in range(3):
        host.append(raw[offset : offset + size])
        offset += size
        launch = list(struct.unpack_from("<7I", raw, offset))
        times = list(struct.unpack_from("<41f", raw, offset + 28))
        require(launch == [256 + n, 8, 1, 32, 8, 1, 40992], "wrong launch geometry")
        require(all(math.isfinite(t) and 0 < t < 1e9 for t in times), "invalid timing")
        timing.append({"launch": launch, "us": times})
        offset += 192
        device.append(raw[offset : offset + size])
        offset += size
    require(sha(b"".join(host)) == host_hash, "different scalar reference")
    return timing, b"".join(device)


def checked(path, digest):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 4_000_000,
        "unsafe input",
    )
    raw = path.read_bytes()
    require(sha(raw) == digest, "changed input")
    return raw


def run(pin):
    root = Path.cwd()
    spec = json.loads(checked(root / "panel.json", pin))
    require(
        set(spec["arms"]) == {"stock", *MODES} and len(spec["lengths"]) == 10,
        "bad build",
    )
    env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
        if k in os.environ
    }
    env.update(HOME=str(root), TMPDIR=str(root), LC_ALL="C", CUDA_CACHE_DISABLE="1")
    card = hardware()
    receipt = {
        "build_sha256": pin,
        "hardware": card,
        "lengths": spec["lengths"],
        "observations": {},
        "serving_authorized": False,
    }
    with zipfile.ZipFile(
        root / "panel.zip", "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        for n in spec["lengths"]:
            require(
                type(n) is int
                and 26 <= n <= 110
                and str(n) not in receipt["observations"],
                "bad size",
            )
            fixture = spec["fixtures"][str(n)]
            data = checked(root / f"{n}.bin", fixture["input"])
            ref = None
            records = []
            for mode in MODES:
                for order in ORDERS:
                    for arm in order:
                        key = mode if arm == "B" else "stock"
                        binary = root / key
                        digest = spec["arms"][key]["binary"]
                        checked(binary, digest)
                        require(hardware() == card, "changed hardware")
                        raw = subprocess.run(
                            [binary, "--device"],
                            input=data,
                            stdout=subprocess.PIPE,
                            check=True,
                            timeout=60,
                            env=env,
                        ).stdout
                        timings, values = parse(
                            raw, n, card["device_sha256"], fixture["host"]
                        )
                        if ref is None:
                            ref = values
                            archive.writestr(f"{n}.f32", values)
                        require(ref == values, "different device values")
                        records.append(
                            {
                                "mode": mode,
                                "arm": arm,
                                "binary": digest,
                                "output": sha(values),
                                "timings": timings,
                            }
                        )
            receipt["observations"][str(n)] = records
            print("finished rows", n, flush=True)
        require(hardware() == card, "changed hardware")
        archive.writestr(
            "receipt.json", json.dumps(receipt, sort_keys=True, allow_nan=False)
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("expected pinned panel digest")
    run(sys.argv[1])
