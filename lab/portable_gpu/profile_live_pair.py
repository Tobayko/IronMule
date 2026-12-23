"""Fresh J16 measurements after the live-Y screen, with a separate scatter probe.

The native worker requires a per-position challenge. The controller retains
the original study, device and transport receipt independently. This is a
consistency check for a trusted host, not hardware attestation.
"""

from __future__ import annotations

import io
import json
import os
import re
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

if __package__:
    from . import profile_pair_panel as pair
else:
    import profile_pair_panel as pair

frames = pair.frames
sha, require = frames.sha, frames.require
VERSION = "sm86-j16-probe-v1"
BUILD = "6b9201e2ccfa9224c77d534b66eb3da4209a46f1ab626fbe626d66e7513c9244"
GENERATOR = "af0fb319d423599d7d0054c1fefb658a0192d9be67579bee0873532c01918551"
PAIR = "78a50de6dcab88279a0bf6b4ba1f03ff85af48f7485f4d545a371ae476fd952b"
READER = "edc7fcfd13307dbcab9105df72948ba1e6a8b6ef79d40d4d68f5d7f81e93afba"
TAGS = {"stock": 0x53544F43, pair.MODE: 0x50414952}
DENY = {"g2": False, "serving_authorized": False}
HEAD = struct.Struct("<6I32s")
EXTRA = HEAD.size + 32 * 4
CLOCK = struct.Struct("<7I41f")


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _scripts():
    return {
        "profile_live_pair.py": Path(__file__).read_bytes(),
        "profile_pair_panel.py": frames.checked(Path(pair.__file__), PAIR),
        "profile_panel_worker.py": frames.checked(Path(frames.__file__), READER),
    }


def _manifest(root):
    spec = json.loads(frames.checked(root / "compile-only.json", BUILD))
    require(
        spec["version"] == VERSION
        and spec["device_measurements"] == 0
        and spec["serving_authorized"] is spec["g2"] is False
        and spec["fixtures"] == {"298": {"input": pair.INPUT, "host": pair.HOST}}
        and set(spec["arms"]) == set(pair.ARMS)
        and all(
            a["device_code"] == pair.CODES[k] and a["graph_tag"] == TAGS[k]
            for k, a in spec["arms"].items()
        ),
        "unbound J16 executable",
    )
    files = {name: sha(content) for name, content in _scripts().items()}
    files.update({arm: spec["arms"][arm]["binary"] for arm in pair.ARMS})
    files["298.bin"] = pair.INPUT
    for name, pin in files.items():
        path = root / name
        frames.checked(path, pin)
        require(path.stat().st_nlink == 1, "aliased input")
    return spec, encode(
        {
            "version": VERSION,
            "build": BUILD,
            "files": files,
            "schedule": list(pair._schedule()),
            "repeats": 41,
            "probe_bytes": EXTRA,
            "native_only": True,
            **DENY,
        }
    )


def prepare(compiled, destination):
    from . import profile_live_pair_build, profile_trial

    profile_trial.prefix_sources()
    frames.checked(Path(profile_live_pair_build.__file__), GENERATOR)
    data = _scripts()
    data["compile-only.json"] = frames.checked(compiled / "compile-only.json", BUILD)
    spec = json.loads(data["compile-only.json"])
    require(spec["parent"] == profile_trial.PAIR_BUILD, "foreign J16 parent")
    for key in pair.ARMS:
        item = spec["arms"][key]
        require(
            item["worker"] == sha(profile_live_pair_build.program(key)),
            "J16 source drift",
        )
        data[key] = frames.checked(compiled / key, item["binary"])
    data["298.bin"] = frames.checked(compiled / "298.bin", pair.INPUT)
    require(destination.resolve() == destination.absolute(), "invalid worker directory")
    destination.mkdir(mode=0o700, exist_ok=False)
    for name, raw in data.items():
        path = destination / name
        with path.open("xb") as file:
            file.write(raw)
        path.chmod(0o500 if name in pair.ARMS else 0o400)
    _, manifest = _manifest(destination)
    with (destination / "panel.json").open("xb") as file:
        file.write(manifest)
    return sha(manifest)


def bound(root, pin, study, review, receipt, challenge, device):
    pins = (pin, study, review, receipt, challenge, device, BUILD, "0" * 64)
    require(
        all(type(k) is str and re.fullmatch("[0-9a-f]{64}", k) for k in pins)
        and len(set(pins)) == len(pins),
        "overlapping or invalid anchors",
    )
    require(root.resolve() == root.absolute(), "redirected worker")
    spec, manifest = _manifest(root)
    require(frames.checked(root / "panel.json", pin) == manifest, "changed panel")
    return spec


def _header(card, pin, study, review, receipt, challenge, device):
    require(card["device_sha256"] == device, "wrong card")
    return {
        "version": VERSION,
        "manifest": pin,
        "study": study,
        "j8_review": review,
        "j8_receipt": receipt,
        "challenge": challenge,
        "hardware": card,
        "native_only": True,
        "observations": [],
        **DENY,
    }


def _nonce(session, step, binary):
    return bytes.fromhex(sha(encode([session, step, binary, pair.INPUT])))


def _witness(key, case, nonce, output):
    """Read the 32 expected samples via the inverse block rotation."""
    require(len(output) == pair.SIZE, "incomplete device result")
    samples = []
    for group in range(32):
        shift = 1 + (nonce[group] + case) % 15
        src = group * 16 + (nonce[group] - shift) % 16
        col = (nonce[(group + 1) % 32] + case * 97) % 512
        offset = (src * 512 + col) * 4
        samples.append(output[offset : offset + 4])
    return HEAD.pack(
        0x4A365731, TAGS[key], case, 2 if key == pair.MODE else 0, 16, 41, nonce
    ) + b"".join(samples)


def _parse(raw, device, key, nonce):
    block = 2 * pair.SIZE + CLOCK.size
    require(len(raw) == 16 + 3 * (block + EXTRA), "incomplete J16 response")
    standard = bytearray(raw[:16])
    for case in range(3):
        start = 16 + case * (block + EXTRA)
        end = start + block
        standard.extend(raw[start:end])
        require(
            raw[end : end + EXTRA]
            == _witness(key, case, nonce, raw[end - pair.SIZE : end]),
            "different graph, challenge or probe",
        )
    return pair.parse(bytes(standard), device, pair.HOST)


def _entry(step, binary, clocks, body, nonce):
    block, order, arm, _ = step
    return {
        "block": block,
        "order": order,
        "arm": arm,
        "binary": binary,
        "clocks": clocks.hex(),
        "frame": sha(nonce + body),
    }


def run(pin, study, review, receipt, challenge, device):
    root = Path.cwd()
    pins = (pin, study, review, receipt, challenge, device)
    spec = bound(root, *pins)
    card = frames.hardware()
    report = _header(card, *pins)
    session = sha(encode(report))
    env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
        if k in os.environ
    }
    env.update(
        HOME=str(root),
        TMPDIR=str(root),
        LC_ALL="C",
        CUDA_CACHE_DISABLE="1",
        CUDA_DISABLE_PTX_JIT="1",
        CUDA_DISABLE_JIT="1",
    )
    ref = None
    with zipfile.ZipFile(
        root / "live-pair.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        for step in pair._schedule():
            key = step[3]
            binary = spec["arms"][key]["binary"]
            frames.checked(root / key, binary)
            require(frames.hardware() == card, "changed hardware")
            nonce = _nonce(session, step, binary)
            data = frames.checked(root / "298.bin", pair.INPUT)
            raw = subprocess.run(
                [root / key, "--device"],
                input=nonce + data,
                stdout=subprocess.PIPE,
                timeout=60,
                check=True,
                env=env,
            ).stdout
            series, _, output = _parse(raw, device, key, nonce)
            if ref is None:
                ref = output
                archive.writestr("298.f32", output)
            require(output == ref, "different paired device values")
            clocks = b"".join(CLOCK.pack(*t["launch"], *t["us"]) for t in series)
            report["observations"].append(_entry(step, binary, clocks, raw[16:], nonce))
        require(frames.hardware() == card, "changed hardware")
        bound(root, *pins)
        archive.writestr("receipt.json", encode(report))


def _records(entries, spec, host, output, session):
    """Rebuild the native frames and reject any reused individual series."""
    require(
        type(entries) is list
        and len(entries) == 18
        and len(host) == len(output) == 3 * pair.SIZE,
        "incomplete paired grid",
    )
    seen = set()
    rows = []
    digest = sha(output)
    for step, record in zip(pair._schedule(), entries, strict=True):
        block, _, arm, key = step
        binary = spec["arms"][key]["binary"]
        nonce = _nonce(session, step, binary)
        raw = bytes.fromhex(record["clocks"])
        require(len(raw) == 3 * CLOCK.size, "incomplete clocks")
        timings = []
        parts = []
        for i in range(3):
            off = i * pair.SIZE
            case = output[off : off + pair.SIZE]
            clocks = raw[i * CLOCK.size : (i + 1) * CLOCK.size]
            values = CLOCK.unpack(clocks)
            pattern = {"launch": list(values[:7]), "us": list(values[7:])}
            pair._median(pattern)
            times = clocks[28:]
            require(times not in seen, "reused timing series")
            seen.add(times)
            timings.append(pattern)
            parts.extend(
                (
                    host[off : off + pair.SIZE],
                    clocks,
                    case,
                    _witness(key, i, nonce, case),
                )
            )
        expected = _entry(step, binary, raw, b"".join(parts), nonce)
        require(encode(record) == encode(expected), "J16 native frame mismatch")
        rows.append(
            {
                "block": block,
                "mode": pair.MODE,
                "arm": arm,
                "binary": binary,
                "output": digest,
                "timings": timings,
            }
        )
    require(len(seen) == 54, "incomplete paired coverage")
    return rows


def verify(content, digest, root, previous, *, pins, hardware):
    """Recompute all controls, graph evidence and the full independent numeric oracle."""
    import numpy as np

    from . import layout_oracle, profile_trial, profile_y_panel

    profile_trial.prefix_sources()
    spec = bound(root, *pins)
    profile_y_panel._card(hardware, pins[-1])
    require(
        type(content) is bytes
        and 0 < len(content) <= 32 << 20
        and sha(content) == digest,
        "J16 transport mismatch",
    )
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        require(
            archive.namelist() == ["298.f32", "receipt.json"]
            and archive.getinfo("298.f32").file_size == 3 * pair.SIZE
            and archive.getinfo("receipt.json").file_size < 1 << 20,
            "unexpected J16 members",
        )
        raw = archive.read("receipt.json")
        expected = _header(hardware, *pins)
        session = sha(encode(expected))
        entries = json.loads(raw)["observations"]
        expected["observations"] = entries
        require(encode(expected) == raw, "different J16 hardware or study")
        output = archive.read("298.f32")
    host = pair._host(previous)
    rows = _records(entries, spec, host, output, session)
    for row in rows:
        layout_oracle.arm_medians(row["timings"], "A", None, True)
    result = {298: pair.score(298, rows, spec, sha(output))}
    frame = frames.checked(root / "298.bin", pair.INPUT)
    tables = np.frombuffer(frame, dtype="<i4").reshape(3, 405, 4)
    layout_oracle.check_numerics(
        {"host.f32": host, "device.f32": output},
        layout_oracle.expected(tables),
        device=True,
    )
    return {
        "version": VERSION,
        "manifest": pins[0],
        "study": pins[1],
        "j8_review": pins[2],
        "j8_receipt": pins[3],
        "hardware": hardware,
        "receipt": digest,
        "comparisons": result[298][pair.MODE],
        **pair.rank(result),
    }


if __name__ == "__main__":
    if len(sys.argv) != 7:
        raise SystemExit(
            "expected manifest, study, J8 review, J8 receipt, challenge and device"
        )
    run(*sys.argv[1:])
