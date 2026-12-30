"""Reproduce the CPU-only compiler and CUPTI iteration checks offline.

Run only as a dedicated lab process, without other children or profilers.
The evidence folder is data. Never execute commands from an unpinned plan.
"""

import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_mirror207 as fixture
from . import dream_sdk154 as sdk
from .dream_match import need

PLANS = {
    "sdk209": "f7b14e2348e7bd635f09f568771d6f0d53cbe328796933f8ebd4496540e3fa75",
    "wire210": "1283248e50e58437a3a38fb0471c645bec3ea36bfb2f77031ac09c2ab0514eca",
}


def vectors(profile, reference):
    records = fixture.fixture(profile, reference, fixture.cases.SHAPES[0])[-2]
    rows = []
    for i, rec in enumerate(records):
        seq = json.loads(rec.raw)["traceEvents"][::-1]
        key = seq[0]["name"].split(".")[-1]
        base = (1 << 60) + i * 40000000 + 197

        def times(v, origin=base):
            t = origin + v["ts"] * 1000
            return t, t + v["dur"] * 1000

        rows.append((int(key[:16], 16), *times(seq[0]), len(seq) // 2))
        for host, kernel in zip(seq[1::2], seq[2::2], strict=True):
            args = kernel["args"]
            need(
                host["args"]["correlation"] == args["correlation"]
                and host["name"] == "cudaLaunchKernel",
                "unexpected launch",
            )
            rows.append(
                (
                    args["correlation"],
                    *times(host),
                    *times(kernel),
                    *args["grid"],
                    *args["block"],
                    kernel["name"],
                )
            )
    return b"".join((" ".join(map(str, row)) + "\n").encode() for row in rows)


def run(directory, kit, stimulus, plan_raw, tag):
    need(
        __debug__ and tag in PLANS and sha(plan_raw) == PLANS[tag],
        "untrusted compiler plan",
    )
    plan = json.loads(plan_raw)
    args = plan["args"]
    folder = directory / tag
    source = folder / "src"
    source.mkdir(mode=0o700, parents=True)
    for k, digest in plan["inputs"].items():
        raw = Path(__file__).with_name(k).read_bytes()
        need(sha(raw) == digest, "different source")
        (source / ("main.cpp" if k.endswith(".cpp") else k)).write_bytes(raw)
    mounts = [
        {"/src": source, "/sdk": kit},
        {"/assembly": folder / "assembly"},
        {"/cpp": folder / "object", "/libcupti.so.12": kit / "libcupti.so.12"},
        {"/app": folder / "bin", "/deps/libcupti.so.12": kit / "libcupti.so.12"},
    ]
    if tag == "wire210":
        mounts[-1]["/vectors"] = stimulus
    for i, output in enumerate(("assembly", "object", "bin", None)):
        out = folder / output if output else None
        if out:
            out.mkdir(mode=0o700)
        with sdk.reap.collector() as children:
            task = sdk.box.run(
                args[i],
                mounts[i],
                out,
                env={"LD_LIBRARY_PATH": "/deps"} if not out else None,
                timeout=70,
            )
        need(
            children == [0]
            and not task.returncode
            and not task.stderr
            and not (out and task.stdout),
            f"incomplete sandbox {tag} stage {i}, workers {children}, exit {task.returncode}, stderr bytes {len(task.stderr)}, stdout bytes {len(task.stdout)}",
        )
    return sha((folder / "bin/host").read_bytes()), sha(task.stdout)


def reproduce(evidence, archive, wheels):
    from . import dream_observe208_memory as previous

    need(
        __debug__ and sha(archive.read_bytes()) == previous.EXTERNAL,
        "wrong device archive",
    )
    reference = previous.source.pinned(
        evidence / "reference.json", previous.INPUTS["reference.json"]
    )
    with ZipFile(archive) as z:
        data = vectors(z.read("profile.zip"), reference)
    need(
        sha(data) == "8c6817c2fdb0f7d8787aa67dbaa32ec5075cc62a6b4971376c6b4941008cd36a",
        "different inputs",
    )
    with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
        base = Path(temp)
        kit = base / "sdk"
        for k, raw in sdk.extract(wheels).items():
            dest = kit / k
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            dest.write_bytes(raw)
        stimulus = base / "vectors"
        stimulus.write_bytes(data)
        return {
            tag: run(
                base,
                kit,
                stimulus,
                previous.source.pinned(evidence / (tag + "-plan.json"), digest),
                tag,
            )
            for tag, digest in PLANS.items()
        }
