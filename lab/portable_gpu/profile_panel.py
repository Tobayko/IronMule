"""Build the profiled SM86 J=8 experiments once for all observed mixed grids.

Only prompt lengths come from the capture. The synthetic expert tables and
numerical oracle are independent of device results. The lab never installs
a binary or selects a serving plan.
"""

from __future__ import annotations

import math
import shutil
import struct
from pathlib import Path

import numpy as np

from ironmule._experience_store import encode, sha

from . import layout_lab, profile_mmq, short_oracle

# All J=8 mixed grids from the two pinned A6000 captures. Check the original
# 62-row worker as well as singleton, paired and ragged shapes.
LENGTHS = (62, 110, 31, 26, 55, 60, 35, 30, 27, 52)
ARMS = ("stock", *profile_mmq.MODES)
CAPTURE = "b5e8fa52f0e04d220d8cf865bebefadde38bbaa5d6b24286dc9781ad9ebab8ff"


def _slots(n):
    if type(n) is not int or n not in LENGTHS or math.gcd(n * 8, 37) != 1:
        raise ValueError("unsupported MMQ grid or nonbijective routing")
    return n * 8


def _split(slots, prefix, step):
    q, r = divmod(slots - sum(prefix), step)
    return prefix + [step] * q + ([r] if r else [])


def cases(n):
    """Cover every routed destination once, including a live last expert."""
    slots = _slots(n)
    if n == 62:
        return short_oracle.cases()
    shapes = (
        [n] * 8,
        _split(slots, [1, 7, 8, 9], 17),
        _split(slots, list(range(1, 9)), 11),
    )
    if n == 110:
        # Keep the independent pre-study 110-row arithmetic check reproducible.
        shapes = (shapes[0], shapes[1], list(range(1, 9)) + [11] * 75 + [19])
    tables = np.zeros((3, 256 + n, 4), dtype="<i4")
    for trial, counts in enumerate(shapes):
        experts = sorted(
            (37 * i + 83 * trial) % 255 for i in range(len(counts) - 1)
        ) + [255]
        if len(set(experts)) != len(counts) or sum(counts) != slots or max(counts) > n:
            raise ValueError("invalid expert counts")
        start = 0
        for expert, count in zip(experts, counts, strict=True):
            end = start + count
            while min(end, start + 8) > (seam := (start + 7) // 8) * 8:
                high = min(end, start + 8)
                tables[trial, seam] = expert, start, high, 0
                start = high
            tables[trial, n + expert] = expert, start, end, 0
            start = end
    return tables


def payload(n):
    return struct.pack("<I", n) + cases(n).tobytes()


def worker():
    """Only the host harness takes a size. Keep the device template fixed."""
    source = profile_mmq._fixture(8, None)[0].decode()
    anchor = "    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));"
    edits = (
        (
            anchor,
            anchor
            + "\n    require(params.func == (void *) mul_mat_q<GGML_TYPE_Q4_K, 8, false, GGML_PREC_Q8, true, false>);",
        ),
        ("Three fixed 62-token shapes", "Three routing patterns per observed shape"),
        (
            "constexpr int rows = 512, slots = 496, experts = 256, depth = 2048, columns = 318;",
            "constexpr int rows = 512, experts = 256, depth = 2048;\nstatic int slots, columns, outputs;",
        ),
        ("constexpr int outputs = rows * slots, guard", "constexpr int guard"),
        (
            "std::array<ggml_cuda_mm_id_tile_spec, columns>",
            "std::vector<ggml_cuda_mm_id_tile_spec>",
        ),
        ("std::array<int, slots> coverage = {};", "std::vector<int> coverage(slots);"),
        ("62*sy, outputs", "(slots/8)*sy, outputs"),
        ("        table spec;", "        table spec(columns);"),
        (
            "    const bool gpu =",
            """    unsigned n = 0;
    require(std::fread(&n, sizeof(n), 1, stdin) == 1);
    require("""
            + " || ".join(f"n == {n}" for n in LENGTHS)
            + """);
    slots = 8*n;
    columns = 256+n;
    outputs = rows*slots;
    const bool gpu =""",
        ),
    )
    for old, new in edits:
        source = profile_mmq._once(source, old, new)
    return source.encode()


def numerical(n, host, device=None):
    """Reconstruct packed arithmetic separately and check the scattered result."""
    slots = _slots(n)
    reference = short_oracle.expected(cases(n), tokens=n)
    if len(host) != 3 * slots * 512 * 4 or not np.allclose(
        np.frombuffer(host, "<f4").reshape(reference.shape),
        reference,
        rtol=1e-6,
        atol=1e-8,
    ):
        raise ValueError("incorrect packed host values")
    if device is not None:
        if len(device) != len(host):
            raise ValueError("wrong device frame length")
        for i, out in enumerate(np.frombuffer(device, "<f4").reshape(reference.shape)):
            ids = (37 * np.arange(slots) + 97 * i) % slots
            if not np.isfinite(out).all() or not np.allclose(
                out[ids], reference[i], rtol=3e-5, atol=2e-7
            ):
                raise ValueError("incorrect device value or destination")


def build(root: Path, tree: Path, *, libraries=None):
    """Compile on a CPU host. Never invoke a worker in device mode here."""
    if not shutil.which("nvcc"):
        raise RuntimeError("NVCC missing")
    headers = layout_lab._headers(tree)
    root.mkdir(mode=0o700, exist_ok=False)
    for name, body in headers.items():
        dest = root / name
        dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        dest.write_bytes(body)
    code = worker()
    (root / "panel.cu").write_bytes(code)
    flags = [shutil.which("nvcc"), *layout_lab.SERVICE_FLAGS, "panel.cu"]
    version = (
        layout_lab._run([flags[0], "--version"], root, timeout=15)
        .decode()
        .strip()
        .splitlines()[-1]
    )
    stock = headers[layout_lab.TARGET]
    controls, arms = {}, {}
    for name in ARMS:
        header = stock if name == "stock" else profile_mmq.generate(stock, 8, name)
        (root / layout_lab.TARGET).write_bytes(header)
        layout_lab._run([*flags, "--cubin", "-o", "panel.cubin"], root, timeout=120)
        sections = profile_mmq._code((root / "panel.cubin").read_bytes(), 8)
        target = sections.pop("routed")
        if name == "stock":
            controls = sections
        if not sections or sections != controls:
            raise ValueError("unrelated device code changed")
        layout_lab._run([*flags, "-o", name], root, timeout=120)
        arms[name] = {
            "header": sha(header),
            "device_code": target,
            "binary": sha((root / name).read_bytes()),
        }
    if len({v["device_code"] for v in arms.values()}) != len(ARMS):
        raise ValueError("unchanged specialization")
    fixtures = {}
    for n in LENGTHS:
        frame = payload(n)
        ref = None
        for name in ARMS:
            raw = layout_lab._run(
                [root / name, "--host"], root, payload=frame, libraries=libraries
            )
            if ref is None:
                numerical(n, raw)
                ref = raw
            elif raw != ref:
                raise ValueError("changed host reference")
        (root / f"{n}.bin").write_bytes(frame)
        (root / f"{n}.host").write_bytes(ref)
        fixtures[str(n)] = {"input": sha(frame), "host": sha(ref)}
        print("checked host rows", n, flush=True)
    spec = {
        "arms": arms,
        "fixtures": fixtures,
        "worker": sha(code),
        "nvcc": version,
        "capture": CAPTURE,
        "lengths": list(LENGTHS),
    }
    (root / "panel.json").write_bytes(encode(spec))
    return spec


def score(n, records, spec, digest):
    """Retain every signed comparison. A tie cannot nominate a variant."""
    import statistics

    from . import layout_oracle

    _slots(n)
    if type(records) is not list or len(records) != 12:
        raise ValueError("incomplete observations")
    it = iter(records)
    scores = {}
    for mode in profile_mmq.MODES:
        comparisons = []
        for order in layout_oracle.ORDERS:
            times = {}
            for arm in order:
                row = next(it)
                key = mode if arm == "B" else "stock"
                if (
                    row["arm"] != arm
                    or row["mode"] != mode
                    or row["binary"] != spec["arms"][key]["binary"]
                    or row["output"] != digest
                    or len(row["timings"]) != 3
                ):
                    raise ValueError("order, kernel or output mismatch")
                times[arm] = []
                for item in row["timings"]:
                    us = item["us"]
                    if (
                        encode(item["launch"])
                        != encode([256 + n, 8, 1, 32, 8, 1, 40992])
                        or type(us) is not list
                        or len(us) != layout_oracle.REPEATS
                        or any(
                            type(t) not in (int, float) or not 0 < t < 1e9 for t in us
                        )
                    ):
                        raise ValueError("bad geometry or timing")
                    times[arm].append(statistics.median(us))
            for case, (a, b, aa) in enumerate(
                zip(times["A"], times["B"], times["AA"], strict=True)
            ):
                comparisons.append(
                    {
                        "rows": n,
                        "order": list(order),
                        "case": case,
                        "A": a,
                        "B": b,
                        "AA": aa,
                        "gain": 1 - b / min(a, aa),
                    }
                )
        scores[mode] = comparisons
    return scores


def rank(results):
    """Require both orders on every fixture of every size and a unique best minimum."""
    import statistics

    if set(results) != set(LENGTHS):
        raise ValueError("incomplete panel")
    summary = {}
    for mode in profile_mmq.MODES:
        gains = [item["gain"] for n in LENGTHS for item in results[n][mode]]
        if len(gains) != 6 * len(LENGTHS) or not all(math.isfinite(g) for g in gains):
            raise ValueError("incomplete comparisons")
        summary[mode] = {
            "wins": sum(g > 0 for g in gains),
            "ties": gains.count(0),
            "losses": sum(g < 0 for g in gains),
            "worst": min(gains),
            "median": statistics.median(gains),
            "best": max(gains),
        }
    best = max(item["worst"] for item in summary.values())
    leaders = [k for k, item in summary.items() if item["worst"] == best and best > 0]
    return {
        "summary": summary,
        "isolated_pick": leaders[0] if len(leaders) == 1 else None,
        "serving_authorized": False,
        "g2": False,
    }


def verify(archive, digest, root, *, spec_digest):
    """Independently regrade local synthetic outputs from the original receipt."""
    import json
    from zipfile import ZipFile

    from ironmule._experience_store import DIGEST

    raw = (root / "panel.json").read_bytes()
    if sha(raw) != spec_digest or sha(archive.read_bytes()) != digest:
        raise ValueError("changed build or receipt")
    spec = json.loads(raw)
    if (
        spec["lengths"] != list(LENGTHS)
        or spec["capture"] != CAPTURE
        or spec["worker"] != sha(worker())
        or len({spec["arms"][name]["device_code"] for name in ARMS}) != 3
    ):
        raise ValueError("foreign input")
    for name in ARMS:
        if sha((root / name).read_bytes()) != spec["arms"][name]["binary"]:
            raise ValueError("changed binary")
    results = {}
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(
            ["receipt.json", *[f"{n}.f32" for n in LENGTHS]]
        ) or any(info.file_size > 6_000_000 for info in z.infolist()):
            raise ValueError("unexpected archive")
        data = json.loads(z.read("receipt.json"))
        card = data["hardware"]
        if (
            card["gpu"] != "NVIDIA RTX A6000"
            or card["cc"] != "8.6"
            or card["vram_mib"] <= 44000
            or not DIGEST.fullmatch(card["device_sha256"])
            or not card["driver"]
            or data["lengths"] != list(LENGTHS)
            or data["build_sha256"] != spec_digest
            or set(data["observations"]) != set(map(str, LENGTHS))
            or data["serving_authorized"] is not False
        ):
            raise ValueError("device or protocol mismatch")
        for n in LENGTHS:
            host, device = (root / f"{n}.host").read_bytes(), z.read(f"{n}.f32")
            if spec["fixtures"][str(n)] != {
                "input": sha(payload(n)),
                "host": sha(host),
            }:
                raise ValueError("changed fixture")
            numerical(n, host, device)
            results[n] = score(n, data["observations"][str(n)], spec, sha(device))
    return dict(
        hardware=card,
        build=spec_digest,
        receipt=digest,
        comparisons=results,
        **rank(results),
    )
