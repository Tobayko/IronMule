"""One private bounded-Y J8 experiment. No rental, HTTP or serving authority.

The CPU controller prepares a pinned worker directory. An external
supervisor must supply the fresh challenge and expected device hash.
The independent replay needs the original host fixtures and controller pins.
"""

from __future__ import annotations

import io
import json
import os
import re
import statistics
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

if __package__:
    from . import profile_panel_worker as frames
else:
    import profile_panel_worker as frames

MODE = "bounded-y"
VERSION = "sm86-j8-bounded-y-v1"
ROWS = (62, 110, 31, 26, 55, 60, 35, 30, 27, 52, 29)
BUILD = "2127e42f53a633df310203cfc60ae06745be927f86baeb312e7582bcda8a2133"
READER = "edc7fcfd13307dbcab9105df72948ba1e6a8b6ef79d40d4d68f5d7f81e93afba"
GENERATOR = "690802d668f14a0d512b70dbe8395f985b02bd4398a8360405ea2529e0922be5"
ARMS = ("stock", MODE)
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))
require = frames.require
sha = frames.sha


def _encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _schedule():
    for block in range(3):
        for order in ORDERS:
            for arm in order:
                yield block, order, arm, MODE if arm == "B" else "stock"


def _spec(root):
    spec = json.loads(frames.checked(root / "compile-only.json", BUILD))
    require(
        spec["mode"] == MODE
        and spec["device_measurements"] == 0
        and spec["g2"] is spec["serving_authorized"] is False
        and set(spec["fixtures"]) == set(map(str, ROWS)),
        "wrong experiment",
    )
    return spec


def _files(root, spec):
    files = {name: spec["arms"][name]["binary"] for name in ARMS}
    files.update({f"{n}.bin": spec["fixtures"][str(n)]["input"] for n in ROWS})
    files["profile_y_panel.py"] = sha(Path(__file__).read_bytes())
    files["profile_panel_worker.py"] = READER
    for name, pin in files.items():
        frames.checked(root / name, pin)
    return _encode(
        {
            "version": VERSION,
            "build": BUILD,
            "files": files,
            "rows": ROWS,
            "schedule": list(_schedule()),
            "repeats": 41,
            "native_only": True,
            "g2": False,
            "serving_authorized": False,
        }
    )


def prepare(compiled, previous, destination):
    """Prepare a separate, non-serving panel. Only copy independently pinned bytes."""
    from . import profile_panel, profile_trial, profile_y_copy

    profile_trial.prefix_sources()
    require(profile_panel.LENGTHS == ROWS, "missing prefix inputs")
    frames.checked(Path(profile_y_copy.__file__), GENERATOR)
    spec = _spec(compiled)
    require(
        spec["arms"][MODE]["worker"] == sha(profile_y_copy.worker()), "wrong generator"
    )
    data = {a: frames.checked(compiled / a, spec["arms"][a]["binary"]) for a in ARMS}
    data["profile_panel_worker.py"] = frames.checked(Path(frames.__file__), READER)
    data["profile_y_panel.py"] = Path(__file__).read_bytes()
    data["compile-only.json"] = frames.checked(compiled / "compile-only.json", BUILD)
    for n in ROWS:
        frame = profile_panel.payload(n)
        host = _host(previous, n, spec)
        profile_panel.numerical(n, host)
        require(sha(frame) == spec["fixtures"][str(n)]["input"], "fixture drift")
        data[f"{n}.bin"] = frame
    require(destination.resolve() == destination.absolute(), "unsafe panel directory")
    destination.mkdir(mode=0o700, exist_ok=False)
    for key, raw in data.items():
        path = destination / key
        with path.open("xb") as file:
            file.write(raw)
        path.chmod(0o500 if key in ARMS else 0o400)
    manifest = _files(destination, spec)
    (destination / "panel.json").write_bytes(manifest)
    return sha(manifest)


def _host(previous, n, spec):
    path = previous / f"{n}.host"
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == 3 * 8 * n * 512 * 4,
        "unsafe host fixture",
    )
    host = path.read_bytes()
    require(sha(host) == spec["fixtures"][str(n)]["host"], "host drift")
    return host


def _bound(root, pin, challenge, device):
    frames.checked(Path(frames.__file__), READER)
    require(
        all(
            type(s) is str and re.fullmatch("[0-9a-f]{64}", s)
            for s in (pin, challenge, device)
        )
        and len({pin, challenge, device, BUILD, "0" * 64}) == 5,
        "invalid external pins",
    )
    spec = _spec(root)
    require(
        frames.checked(root / "panel.json", pin) == _files(root, spec), "panel mismatch"
    )
    return spec


def _card(card, device):
    require(
        set(card) == {"gpu", "cc", "cpu", "driver", "vram_mib", "device_sha256"}
        and card["gpu"] == "NVIDIA RTX A6000"
        and card["cc"] == "8.6"
        and type(card["vram_mib"]) is int
        and card["vram_mib"] > 44000
        and all(type(card[k]) is str and card[k].strip() for k in ("cpu", "driver"))
        and card["device_sha256"] == device,
        "unexpected device",
    )
    return card


def _header(pin, challenge, card):
    return {
        "version": VERSION,
        "manifest": pin,
        "challenge": challenge,
        "hardware": card,
        "observations": {},
        "native_only": True,
        "g2": False,
        "serving_authorized": False,
    }


def _timing(pattern):
    return struct.pack("<7I41f", *pattern["launch"], *pattern["us"])


def _entry(step, binary, clock, body, session):
    block, order, arm, _ = step
    # Bind the original bytes to the run, control position and executable.
    # This detects spliced reports. A trusted out-of-band digest is still required.
    prefix = _encode([session, block, order, arm, binary])
    return {
        "block": block,
        "order": order,
        "arm": arm,
        "binary": binary,
        "clocks": clock.hex(),
        "frame_sha256": sha(prefix + body),
    }


def run(pin, challenge, device):
    """Run the prebuilt programs on the independently identified local A6000."""
    root = Path.cwd()
    spec = _bound(root, pin, challenge, device)
    card = _card(frames.hardware(), device)
    receipt = _header(pin, challenge, card)
    session = sha(_encode(receipt))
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
        root / "bounded-y.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=1
    ) as archive:
        for n in ROWS:
            fixture = spec["fixtures"][str(n)]
            data = frames.checked(root / f"{n}.bin", fixture["input"])
            ref = None
            records = []
            for step in _schedule():
                key = step[3]
                binary = spec["arms"][key]["binary"]
                frames.checked(root / key, binary)
                require(frames.hardware() == card, "changed hardware")
                raw = subprocess.run(
                    [root / key, "--device"],
                    input=data,
                    stdout=subprocess.PIPE,
                    check=True,
                    timeout=60,
                    env=env,
                ).stdout
                timings, values = frames.parse(raw, n, device, fixture["host"])
                if ref is None:
                    ref = values
                    archive.writestr(f"{n}.f32", values)
                require(ref == values, "different device outputs")
                clock = b"".join(_timing(t) for t in timings)
                records.append(_entry(step, binary, clock, raw[16:], session))
            receipt["observations"][str(n)] = records
            print("finished rows", n, flush=True)
        require(frames.hardware() == card, "changed hardware")
        archive.writestr("receipt.json", _encode(receipt))


def _decode(clock, n, seen):
    require(len(clock) == 576, "incomplete timings")
    statistics_by_case = []
    for offset in range(0, 576, 192):
        frame = clock[offset : offset + 192]
        dims = struct.unpack_from("<7I", frame)
        times = struct.unpack_from("<41f", frame, 28)
        require(
            dims == (256 + n, 8, 1, 32, 8, 1, 40992)
            and all(0 < t < 1e9 for t in times),
            "invalid launch or CUDA event",
        )
        require(frame[28:] not in seen, "reused timing sequence")
        seen.add(frame[28:])
        ordered = sorted(times)
        # 41 events. Nearest ranks for p10, p50, p90 and p95 are 5, 21, 37, 39.
        statistics_by_case.append(
            (ordered[20], ordered[36] / ordered[4] - 1, ordered[38])
        )
    return statistics_by_case


def _grade(n, records, spec, host, output, seen, session):
    """Reconstruct each frame after the UUID and compare to the worker digest."""
    size = 8 * n * 512 * 4
    require(
        type(records) is list
        and len(records) == 18
        and len(host) == len(output) == 3 * size,
        "incomplete row",
    )
    times = {}
    cells = []
    for step, record in zip(_schedule(), records, strict=True):
        block, order, arm, key = step
        binary = spec["arms"][key]["binary"]
        raw = bytes.fromhex(record["clocks"])
        times[arm] = _decode(raw, n, seen)
        body = b"".join(
            host[i * size : (i + 1) * size]
            + raw[i * 192 : (i + 1) * 192]
            + output[i * size : (i + 1) * size]
            for i in range(3)
        )
        require(
            _encode(_entry(step, binary, raw, body, session)) == _encode(record),
            "changed frame, schedule or binary",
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
                            key: t[1] for key, t in zip(ORDERS[0], group, strict=True)
                        },
                        "p95": {
                            key: t[2] for key, t in zip(ORDERS[0], group, strict=True)
                        },
                    }
                )
            times.clear()
    return cells


def _diagnostics(cells):
    """Report temporal variability without ever changing the median comparison."""

    def above_both(row):
        return row["B"] > max(row["A"], row["AA"])

    paired = {}
    for c in cells:
        key = (c["rows"], c["block"], c["case"])
        order = tuple(c["order"])
        pair = paired.setdefault(key, {})
        require(order in ORDERS and order not in pair, "duplicate launch order")
        pair[order] = c["B"]
    require(
        len(paired) == 99 and all(len(p) == 2 for p in paired.values()),
        "unpaired order",
    )
    return {
        "wider_than_both": sum(above_both(c["spread"]) for c in cells),
        "p95_losses_among_wins": sum(
            c["gain"] > 0 and above_both(c["p95"]) for c in cells
        ),
        "median_spread": {
            a: statistics.median(c["spread"][a] for c in cells) for a in ORDERS[0]
        },
        "paired_relative_changes": [
            {
                "rows": n,
                "block": b,
                "case": i,
                "change": p[ORDERS[1]] / p[ORDERS[0]] - 1,
            }
            for (n, b, i), p in paired.items()
        ],
    }


def _summary(cells):
    require(len(cells) == 198, "incomplete bounded-Y comparisons")
    gains = [c["gain"] for c in cells]
    return {
        "wins": sum(x > 0 for x in gains),
        "ties": gains.count(0),
        "losses": sum(x < 0 for x in gains),
        "worst": min(gains),
        "median": statistics.median(gains),
        "isolated_pick": MODE if all(x > 0 for x in gains) else None,
        "serving_authorized": False,
        "g2": False,
    }


def verify(archive, digest, root, previous, *, pin, challenge, device):
    """The supervisor supplies its own archive digest, start challenge and device."""
    from . import profile_panel, profile_trial

    profile_trial.prefix_sources()
    spec = _bound(root, pin, challenge, device)
    require(
        not archive.is_symlink()
        and archive.is_file()
        and archive.stat().st_size <= 32 << 20,
        "unsafe archive",
    )

    content = archive.read_bytes()
    require(sha(content) == digest, "unbound receipt")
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
            "invalid panel members",
        )
        raw = z.read("receipt.json")
        receipt = json.loads(raw)
        card = _card(receipt["hardware"], device)
        expected = _header(pin, challenge, card)
        session = sha(_encode(expected))
        observations = receipt["observations"]
        expected["observations"] = observations
        require(
            _encode(expected) == raw and set(observations) == set(map(str, ROWS)),
            "unexpected receipt or challenge",
        )
        for n in ROWS:
            host = _host(previous, n, spec)
            output = z.read(f"{n}.f32")
            profile_panel.numerical(n, host, output)
            cells.extend(
                _grade(n, observations[str(n)], spec, host, output, seen, session)
            )
    require(len(seen) == 594, "incomplete timing coverage")
    return dict(
        version=VERSION,
        manifest=pin,
        receipt=digest,
        hardware=card,
        comparisons=cells,
        diagnostics=_diagnostics(cells),
        **_summary(cells),
    )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("expected manifest digest, fresh challenge, device digest")
    run(*sys.argv[1:])
