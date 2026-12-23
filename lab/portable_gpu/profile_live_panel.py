"""One isolated live-Y J8 study with independent external start and receipt pins.

A worker can report its own graph and submission checks. These are consistency
checks on a trusted worker, not hardware attestation against a dishonest host.
No network, deployment or service selection.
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
    from . import profile_y_panel as common
else:
    import profile_y_panel as common

frames = common.frames
sha, require, encode = frames.sha, frames.require, common._encode
VERSION = "sm86-j8-live-broadcast-v1"
MODE = "live-y"
ARMS = ("stock", MODE)
ROWS = common.ROWS
BUILD = "515aa82af3ddbad14a806b84c39b9212c4e7702abe58d700ce8956c91c3dea31"
GENERATOR = "48df064279fd4c4f427b73ff167efc76ca4de6ff06dc5e26bc01300e3f387074"
COMMON = "b9c381630a9c482b8c7e10c39c7ddea87adc9201f74c2ccc21220dc709fbe065"
DENY = {"g2": False, "serving_authorized": False}
WITNESS = struct.Struct("<6I32s")


def schedule():
    for block, order, arm, _ in common._schedule():
        yield block, order, arm, MODE if arm == "B" else "stock"


def _spec(root):
    spec = json.loads(frames.checked(root / "compile-only.json", BUILD))
    require(
        spec["mode"] == MODE
        and set(spec["arms"]) == set(ARMS)
        and spec["device_measurements"] == 0
        and spec["serving_authorized"] is spec["g2"] is False
        and set(spec["fixtures"]) == set(map(str, ROWS))
        and spec["arms"]["stock"]["graph_tag"] == 0x53544F43
        and spec["arms"][MODE]["graph_tag"] == 0x4C495645,
        "live build mismatch",
    )
    return spec


def _scripts():
    return {
        "profile_live_panel.py": Path(__file__).read_bytes(),
        "profile_y_panel.py": frames.checked(Path(common.__file__), COMMON),
        "profile_panel_worker.py": frames.checked(Path(frames.__file__), common.READER),
    }


def _manifest(root, spec):
    files = {name: sha(content) for name, content in _scripts().items()}
    files.update({arm: spec["arms"][arm]["binary"] for arm in ARMS})
    files.update({f"{n}.bin": spec["fixtures"][str(n)]["input"] for n in ROWS})
    for name, pin in files.items():
        path = root / name
        frames.checked(path, pin)
        require(path.stat().st_nlink == 1, "aliased input")
    return encode(
        {
            "version": VERSION,
            "build": BUILD,
            "files": files,
            "rows": ROWS,
            "schedule": list(schedule()),
            "native_only": True,
            "repeats": 41,
            "witness_bytes": WITNESS.size,
            **DENY,
        }
    )


def prepare(compiled, previous, destination):
    from . import profile_live_build, profile_panel, profile_trial

    profile_trial.prefix_sources()
    frames.checked(Path(profile_live_build.__file__), GENERATOR)
    spec = _spec(compiled)
    data = _scripts()
    data["compile-only.json"] = frames.checked(compiled / "compile-only.json", BUILD)
    for arm in ARMS:
        item = spec["arms"][arm]
        require(sha(profile_live_build.program(arm)) == item["worker"], "source drift")
        data[arm] = frames.checked(compiled / arm, item["binary"])
    for n in ROWS:
        host = common._host(previous, n, spec)
        profile_panel.numerical(n, host)
        data[f"{n}.bin"] = profile_panel.payload(n)
    require(destination.resolve() == destination.absolute(), "invalid worker directory")
    destination.mkdir(mode=0o700, exist_ok=False)
    for name, raw in data.items():
        path = destination / name
        with path.open("xb") as file:
            file.write(raw)
        path.chmod(0o500 if name in ARMS else 0o400)
    manifest = _manifest(destination, spec)
    with (destination / "panel.json").open("xb") as file:
        file.write(manifest)
    return sha(manifest)


def bound(root, pin, study, challenge, device):
    pins = (pin, study, challenge, device, BUILD, "0" * 64)
    require(
        all(type(p) is str and re.fullmatch("[0-9a-f]{64}", p) for p in pins)
        and len(set(pins)) == len(pins),
        "invalid external pins",
    )
    spec = _spec(root)
    require(
        frames.checked(root / "panel.json", pin) == _manifest(root, spec),
        "manifest drift",
    )
    return spec


def _header(pin, study, challenge, card):
    return {
        "version": VERSION,
        "manifest": pin,
        "study": study,
        "challenge": challenge,
        "hardware": card,
        "native_only": True,
        "observations": {},
        **DENY,
    }


def _nonce(session, n, step, spec):
    return bytes.fromhex(
        sha(
            encode(
                [
                    session,
                    n,
                    step,
                    spec["fixtures"][str(n)]["input"],
                    spec["arms"][step[3]]["binary"],
                ]
            )
        )
    )


def _witness(key, case, nonce):
    require(key in ARMS and type(nonce) is bytes and len(nonce) == 32, "witness scope")
    tag, count = (0x4C495645, 2) if key == MODE else (0x53544F43, 0)
    return WITNESS.pack(0x4A385731, tag, case, count, 8, 41, nonce)


def _parse(raw, n, device, host, key, nonce):
    """Check graph evidence from each native case before applying the existing parser."""
    block = 2 * n * 8 * 512 * 4 + 192
    require(len(raw) == 16 + 3 * (block + WITNESS.size), "incomplete live frame")
    standard = bytearray(raw[:16])
    for case in range(3):
        at = 16 + case * (block + WITNESS.size)
        standard.extend(raw[at : at + block])
        require(
            raw[at + block : at + block + WITNESS.size] == _witness(key, case, nonce),
            "graph witness mismatch",
        )
    return frames.parse(bytes(standard), n, device, host)


def _entry(step, binary, clocks, body, nonce):
    block, order, arm, key = step
    return {
        "block": block,
        "order": order,
        "arm": arm,
        "binary": binary,
        "clocks": clocks.hex(),
        "frame_sha256": sha(nonce + body),
        "witnesses": [_witness(key, i, nonce).hex() for i in range(3)],
    }


def run(pin, study, challenge, device):
    root = Path.cwd()
    spec = bound(root, pin, study, challenge, device)
    card = common._card(frames.hardware(), device)
    receipt = _header(pin, study, challenge, card)
    session = sha(encode(receipt))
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
    with zipfile.ZipFile(
        root / "live-y.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        for n in ROWS:
            fixture = spec["fixtures"][str(n)]
            data = frames.checked(root / f"{n}.bin", fixture["input"])
            ref = None
            records = []
            for step in schedule():
                key = step[3]
                binary = spec["arms"][key]["binary"]
                frames.checked(root / key, binary)
                require(frames.hardware() == card, "changed hardware")
                nonce = _nonce(session, n, step, spec)
                raw = subprocess.run(
                    [root / key, "--device"],
                    input=data[:4] + nonce + data[4:],
                    stdout=subprocess.PIPE,
                    timeout=60,
                    check=True,
                    env=env,
                ).stdout
                timings, values = _parse(raw, n, device, fixture["host"], key, nonce)
                if ref is None:
                    ref = values
                    archive.writestr(f"{n}.f32", values)
                require(ref == values, "different device outputs")
                clocks = b"".join(common._timing(t) for t in timings)
                records.append(_entry(step, binary, clocks, raw[16:], nonce))
            receipt["observations"][str(n)] = records
        require(frames.hardware() == card, "changed hardware")
        bound(root, pin, study, challenge, device)
        archive.writestr("receipt.json", encode(receipt))


def _grade(n, records, spec, host, output, seen, session):
    """Reconstruct the native frames, including all three graph witnesses."""
    size = 8 * n * 512 * 4
    require(
        type(records) is list
        and len(records) == 18
        and len(host) == len(output) == size * 3,
        "incomplete row",
    )
    times = {}
    cells = []
    for step, record in zip(schedule(), records, strict=True):
        block, order, arm, key = step
        nonce = _nonce(session, n, step, spec)
        binary = spec["arms"][key]["binary"]
        raw = bytes.fromhex(record["clocks"])
        times[arm] = common._decode(raw, n, seen)
        body = b"".join(
            host[i * size : (i + 1) * size]
            + raw[i * 192 : (i + 1) * 192]
            + output[i * size : (i + 1) * size]
            + _witness(key, i, nonce)
            for i in range(3)
        )
        require(
            encode(_entry(step, binary, raw, body, nonce)) == encode(record),
            "changed witness, frame or schedule",
        )
        if arm == "AA":
            for case, group in enumerate(
                zip(times["A"], times["B"], times["AA"], strict=True)
            ):
                a, b, aa = (t[0] for t in group)
                cells.append(
                    {
                        "rows": n,
                        "block": block,
                        "order": order,
                        "case": case,
                        "A": a,
                        "B": b,
                        "AA": aa,
                        "gain": 1 - b / min(a, aa),
                        "spread": {
                            k: t[1]
                            for k, t in zip(common.ORDERS[0], group, strict=True)
                        },
                        "p95": {
                            k: t[2]
                            for k, t in zip(common.ORDERS[0], group, strict=True)
                        },
                    }
                )
            times.clear()
    return cells


def summary(cells):
    result = common._summary(cells)
    if result["isolated_pick"] is not None:
        require(all(c["gain"] > 0 for c in cells), "incomplete win")
        result["isolated_pick"] = MODE
    return result


def verify(content, digest, root, previous, *, pin, study, challenge, device):
    """Replay the supervisor's separately digested bytes on the controller only."""
    from . import profile_panel, profile_trial

    profile_trial.prefix_sources()
    spec = bound(root, pin, study, challenge, device)
    require(
        type(content) is bytes
        and 0 < len(content) <= 32 << 20
        and sha(content) == digest,
        "unbound archive",
    )
    seen = set()
    cells = []
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = [f"{n}.f32" for n in ROWS] + ["receipt.json"]
        require(
            z.namelist() == names
            and z.getinfo("receipt.json").file_size < 1_000_000
            and all(
                z.getinfo(f"{n}.f32").file_size == 3 * n * 8 * 512 * 4 for n in ROWS
            ),
            "invalid live panel members",
        )
        raw = z.read("receipt.json")
        receipt = json.loads(raw)
        card = common._card(receipt["hardware"], device)
        expected = _header(pin, study, challenge, card)
        session = sha(encode(expected))
        observations = receipt["observations"]
        expected["observations"] = observations
        require(
            encode(expected) == raw
            and type(observations) is dict
            and set(observations) == set(map(str, ROWS)),
            "wrong study or challenge",
        )
        for n in ROWS:
            host = common._host(previous, n, spec)
            output = z.read(f"{n}.f32")
            profile_panel.numerical(n, host, output)
            cells.extend(
                _grade(n, observations[str(n)], spec, host, output, seen, session)
            )
    require(len(seen) == 594, "incomplete event coverage")
    return {
        "version": VERSION,
        "manifest": pin,
        "study": study,
        "receipt": digest,
        "hardware": card,
        "comparisons": cells,
        "diagnostics": common._diagnostics(cells),
        **summary(cells),
    }


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(
            "expected manifest digest, study, fresh challenge, device digest"
        )
    run(*sys.argv[1:])
