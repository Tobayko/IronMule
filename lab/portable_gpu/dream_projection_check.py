"""Private CPU differential check. No candidate has the reference or its output.

Run in a dedicated Linux process with the two pinned V284 files in the
current directory. Give the immutable gate and up bank slices as arguments.
No input data, per-token outputs, tool diagnostics, or models are published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from . import dream_intervention as binding
from . import dream_projection_program as synth
from .dream_projection_worker import invoke

need = binding.need
stock = binding.stock
vectors = binding.dispatch.vectors
POLICIES = binding.dispatch.POLICIES
FLAGS = (
    "-std=c++20",
    "-O2",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fno-lto",
    "-fno-omit-frame-pointer",
    "-D_GLIBCXX_ASSERTIONS",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-mavx2",
    "-mfma",
    "-mf16c",
    "-mavx512f",
    "-mavx512vl",
    "-mavx512bw",
    "-mavx512vnni",
)
CHECKED = (
    "-fsanitize=undefined,bounds-strict,float-cast-overflow",
    "-fno-sanitize-recover=all",
)


def host():
    features = {"avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512_vnni"}
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    masks = [
        set(line.split(":", 1)[1].split()) for line in lines if line.startswith("flags")
    ]
    need(
        masks and all(features <= mask for mask in masks),
        "incomplete host instruction set",
    )


def verified(path, size=None, pin=None):
    info = path.lstat()
    need(
        path.resolve(strict=True) == path
        and stat.S_ISREG(info.st_mode)
        and 0 < info.st_size <= stock.BANK
        and info.st_uid == os.getuid()
        and info.st_mode & 0o077 == 0,
        "unsafe input",
    )
    need(size is None or size == info.st_size, "unexpected size")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    need(pin is None or digest == pin, "changed data")
    return digest


def build(root, checked):
    flags = FLAGS + (CHECKED if checked else ())
    version = invoke(["/usr/bin/g++", "-dumpfullversion"], {}).strip().decode("ascii")
    need(version.replace(".", "").isdigit() and len(version) <= 24, "no compiler")
    src = root / "probe.cpp"
    src.write_bytes(synth.source())
    src.chmod(0o400)
    images, info = {}, {"source": verified(src), "gcc": version, "flags": flags}
    for ref, key in enumerate(("lanes", "direct")):
        path = root / key
        args = [
            "/usr/bin/g++",
            *flags,
            f"-DINDEPENDENT={ref}",
            "/probe.cpp",
            "-o",
            "/out/cpu",
        ]
        need(invoke(args, {"/probe.cpp": src}, path) == b"", "compiler output")
        image = path / "cpu"
        need(list(path.iterdir()) == [image], "unexpected build artifact")
        info[key] = verified(image)
        images[key] = image
    need(info["lanes"] != info["direct"], "identical binaries")
    return images, info


def stream(spec, staged, contract, policy):
    """No scatter buffers in the direct stream. Neither stream carries witnesses."""
    need(policy is None or policy in POLICIES, "unknown variant")
    for i, (y, dest, packets, _, _) in enumerate(staged):
        yield vectors.ranks(i, spec["histograms"][i] if i < 8 else None)
        if policy is None:
            for scale, values in vectors.signed(i):
                yield (
                    struct.pack(
                        "<ee", scale, scale * sum(struct.unpack("<32b", values))
                    )
                    + values
                )
        else:
            yield y
            yield dest
            yield packets[contract["panels"][i]["policies"][policy]["alias"]]


def witnesses(data, other, panel, expected, slots):
    """Count FP32 changes bitwise, so positive and negative zero differ."""

    def sample(b):
        return b"".join(b[j * 4096 : (j + 1) * 4096] for j in slots)

    ref = sample(data)
    need(
        ref == expected and stock.digest(ref) == panel["challenge"], "unmatched oracle"
    )
    mismatches = sum(
        a != b
        for a, b in zip(
            memoryview(ref).cast("I"), memoryview(sample(other)).cast("I"), strict=True
        )
    )
    need(mismatches == panel["split_changes"] > 0, "missing rounding counterexample")
    return mismatches


def summarize(path, spec, staged, direct):
    digests, controls = [], []
    total = sum(stock.LENGTHS) * 8 * 512 * 2 * 4
    verified(path, total * (2 if direct else 1))
    with path.open("rb") as f:
        for i, n in enumerate(stock.LENGTHS):
            count = n * 8 * 512 * 2 * 4
            data = f.read(count)
            need(len(data) == count, "short panel")
            digests.append(stock.digest(data))
            if direct:
                split = f.read(count)
                need(len(split) == count, "short control")
                controls.append(
                    witnesses(data, split, spec["panels"][i], *staged[i][-2:])
                )
        need(
            not f.read(1) and len(set(digests)) == len(stock.LENGTHS), "unbound panels"
        )
    return digests, controls


def damage(buf, fault):
    """Change one field in the first panel of an otherwise complete stream."""
    n = stock.LENGTHS[0]
    cols = n * 8
    dst = cols + 2304 * cols + 8 * 144
    tile = dst + 4 * cols + 32
    if fault == "tag":
        buf[tile + 13] ^= 1
    elif fault == "destination":
        struct.pack_into("<i", buf, dst, -1)
    elif fault == "duplicate":
        buf[tile + 16 : tile + 32] = buf[tile : tile + 16]
    elif fault == "hole":
        struct.pack_into(
            "<i", buf, tile + 8, struct.unpack_from("<i", buf, tile + 4)[0]
        )
    else:
        raise ValueError("unregistered error")


def probe(gate, up, *, checked=True):
    """Return only the public numerical observation."""
    return _run(gate, up, checked, False)[0]


def private_bank(gate, up):
    """Reconstruct the private in-memory oracle input after a full checked run.

    Called by a trusted staging process only. No path, network or persistence
    option is exposed by the CLI. Keep this numeric buffer out of reports.
    """
    from . import dream_projection_oracle as oracle

    result, pairs = _run(gate, up, True, True)
    need(
        tuple(result["panels"]) == oracle.PANELS
        and len(pairs) == oracle.SIZE
        and stock.digest(pairs) == oracle.FULL,
        "changed projection bank",
    )
    return pairs


def _run(gate, up, checked, retain):
    host()
    need(type(retain) is bool and (not retain or checked is True), "unchecked input")
    selected = []
    need(type(checked) is bool, "unknown build")
    spec, records = binding.source.inputs()
    staged, contract = binding.program(spec, records)
    weights = {"/gate": gate, "/up": up}

    def confirm():
        for key, path in weights.items():
            verified(path, stock.BANK, contract["weights"][key[1:]])

    confirm()
    with TemporaryDirectory(dir="/dev/shm") as temp:
        root = Path(temp)
        images, compiler = build(root, checked)
        inputs = {}
        guards = ("tag", "destination", "duplicate", "hole")
        for policy in (None, *POLICIES):
            direct = policy is None
            role = policy or "direct"
            mounts = {**weights, "/cpu": images["direct" if direct else "lanes"]}
            with TemporaryDirectory(dir=root) as work:
                source = Path(work) / "input"
                with source.open("xb") as f:
                    f.writelines(stream(spec, staged, contract, policy))
                source.chmod(0o400)
                inputs[role] = verified(source)
                out = Path(work) / "result"
                need(
                    invoke(["/cpu"], {**mounts, "/input": source}, out) == b"",
                    "unexpected output",
                )
                result = out / "f32"
                need(list(out.iterdir()) == [result], "unexpected result set")
                hashes, controls = summarize(result, spec, staged, direct)
                if direct:
                    expected, splits = hashes, controls
                    if retain:
                        with result.open("rb") as f:
                            for n, digest in zip(stock.LENGTHS, hashes, strict=True):
                                size = n * 8 * 4096
                                buf = f.read(size)
                                need(
                                    stock.digest(buf) == digest, "changed oracle input"
                                )
                                selected.append(buf)
                                f.seek(size, os.SEEK_CUR)  # discard the split control
                            need(not f.read(1), "trailing projection data")
                else:
                    need(hashes == expected and not controls, "numerical mismatch")
                if policy == "legacy":
                    for fault in guards:
                        changed = bytearray(source.read_bytes())
                        damage(changed, fault)
                        broken = Path(work) / fault
                        broken.write_bytes(changed)
                        broken.chmod(0o400)
                        need(verified(broken) != inputs[role], "no intervention")
                        invoke(
                            ["/cpu"],
                            {**mounts, "/input": broken},
                            root / fault,
                            reject=True,
                        )
        confirm()
    return {
        "schema": "ironmule.column-projection/1",
        "platform": "x86_64",
        "compiler": compiler,
        "manifest": binding.MANIFEST,
        "weights": contract["weights"],
        "streams": inputs,
        "lengths": stock.LENGTHS,
        "policies": POLICIES,
        "values_per_policy": sum(stock.LENGTHS) * 8 * 512 * 2,
        "panels": expected,
        "split_changes": splits,
        "witness_pairs": sum(len(r[-1]) for r in staged) * 512,
        "host_rejections": guards,
        "synthetic_routes": True,
        "synthetic_inputs": True,
        "gpu": False,
        "timing": False,
        "service": False,
        "g2": False,
    }, b"".join(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", type=Path)
    parser.add_argument("up", type=Path)
    parser.add_argument(
        "--optimized-only",
        action="store_true",
        help="repeat without sanitizer instrumentation",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            probe(args.gate, args.up, checked=not args.optimized_only), sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
