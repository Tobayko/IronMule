"""Offline Dream investigation of order-specific J8 losses on SM86.

A pinned negative memory can trigger a compile-only experiment. No execution
on a device, trial nomination, runtime registration or change to the Watcher.
"""

from __future__ import annotations

import io
import json
import shutil
import statistics
import zipfile
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import (
    generation_bundle,
    layout_lab,
    paired_watch,
    profile_feedback,
    profile_fixed,
    profile_mmq,
    profile_panel,
    profile_repeat,
    profile_y_copy,
)

MODE = "live-y"
SYMBOL = profile_fixed.SYMBOL.replace("12im_fixed_mmq", "11im_live_mmq")
PARENT = "78059bf1e33b307780ede56007eda922d24e2f7c6c4a5cc3280ede9d92f42ce9"
PARENT_CODE = "a0830bd94d99a8919da779126c8de1564dfb0863d2b5b3559b526d856733323a"
_COPY = """#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y*warp_size + threadIdx.x;

                if (l < J * MMQ_TILE_Y_K) { tile_y[l] = by0[l]; }
            }"""
_LOAD = (
    "        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);"
)
_BARRIER = "        __syncthreads();"
_WAIT = '        asm volatile("cp.async.wait_group 0;" ::: "memory");'
# Each nonempty descriptor has at least one valid vector. Even the ignored
# source pointer stays in range. All warps commit and wait unconditionally.
_ASYNC = r"""            static_assert(sizeof(block_q8_1_mmq) == 9 * 16, "unexpected vector layout");
            const int v = threadIdx.y * warp_size + threadIdx.x;
            if (v < 72) {
                const int valid = v < 9 * tile_y_j_sup;
                const int * src = by0 + (valid ? 4 * v : 0);
                const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(tile_y + 4 * v));
                asm volatile("{ .reg .pred dead;\n\t"
                             "setp.eq.s32 dead, %2, 0;\n\t"
                             "cp.async.cg.shared.global [%0], [%1], 16, dead;\n\t}"
                             :: "r"(addr), "l"(src), "r"(valid) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");"""


def _need(condition, reason):
    if not condition:
        raise ValueError(f"invalid live Y experiment ({reason})")


def _dispatch():
    guard = profile_fixed._launch().replace("im_fixed_mmq", "im_live_mmq")
    anchor = "args.type_x == GGML_TYPE_Q4_K && args.J_best == 8 &&"
    return profile_mmq._once(
        guard,
        anchor,
        anchor
        + "\n                    args.y && reinterpret_cast<uintptr_t>(args.y) % 16 == 0 &&",
    )


def specialize(parent):
    """Only specialize the dedicated J8 clone and its guarded launch."""
    _need(type(parent) is bytes and sha(parent) == PARENT, "J8 parent")
    text = parent.decode()
    start = text.index("static __device__ __forceinline__ void im_process_bounded_y(")
    end = text.index("\n}\n", start) + 3
    helper = text[start:end]
    _need(helper.count(_COPY) == 2 and helper.count(_BARRIER) == 4, "copy schedule")
    helper = profile_mmq._once(
        helper,
        "extern __shared__ int data_mul_mat_q[];\n    int * tile_y = data_mul_mat_q + J;",
        "extern __shared__ __align__(16) int im_stage_data[];\n    int * tile_y = im_stage_data + J;",
    )
    helper = profile_mmq._once(helper, _LOAD + "\n", "").replace(_COPY, _ASYNC)
    # Start X only after issuing Y. One shared Y buffer, so the second
    # transfer must still wait until all readers of the first half finish.
    for index in ("0", "MMQ_TILE_NE_K"):
        point = _BARRIER + f"\n\n        vec_dot(tile_x, tile_y, sum, {index});"
        load = _LOAD + "\n" if index == "0" else ""
        helper = profile_mmq._once(helper, point, load + _WAIT + "\n" + point)
    text = text[:start] + helper + text[end:]
    _need(
        text.count("im_process_bounded_y") == text.count("im_bounded_mmq") == 2, "clone"
    )
    text = text.replace("im_process_bounded_y", "im_process_live_y")
    launch = profile_fixed._launch().replace("im_fixed_mmq", "im_bounded_mmq")
    return (
        profile_mmq._once(text, launch, _dispatch())
        .replace("im_bounded_mmq", "im_live_mmq")
        .encode()
    )


def worker():
    return profile_mmq._once(
        profile_y_copy.worker().decode(), "im_bounded_mmq<8>", "im_live_mmq<8>"
    ).encode()


def _trace(samples):
    """Count consecutive B observations above *both* independent control medians."""
    _need(set(samples) == {"A", "B", "AA"}, "arms")
    for series in samples.values():
        _need(
            len(series) == 41
            and all(type(x) in (float, int) and 0 < x < 1e9 for x in series),
            "timing series",
        )
    medians = {arm: statistics.median(v) for arm, v in samples.items()}
    ceiling = max(medians["A"], medians["AA"])
    slow = [i for i, t in enumerate(samples["B"], 1) if t > ceiling]
    spans = []
    for index in slow:
        if not spans or spans[-1][1] + 1 != index:
            spans.append([index, index])
        else:
            spans[-1][1] = index
    return {
        "medians": medians,
        "above_both": len(slow),
        "spans": spans,
        "longest": max((b - a + 1 for a, b in spans), default=0),
    }


def _tiles(n, descriptions):
    """Count requested input columns per row tile and half, without cache assumptions."""
    _need(len(descriptions) == 256 + n, "descriptor count")
    widths = [0] * 8
    covered = []
    for expert, start, end, reserved in descriptions:
        _need(
            0 <= expert < 256
            and 0 <= start <= end <= 8 * n
            and end - start <= 8
            and reserved == 0,
            "descriptor bounds",
        )
        if end > start:
            widths[end - start - 1] += 1
            covered.extend(range(start, end))
    _need(sorted(covered) == list(range(8 * n)), "destination coverage")
    return {"by_width": widths, "live": len(covered), "padded": 8 * sum(widths)}


def _diagnose(records, advice):
    plan = profile_y_copy._plan(advice)
    _need(set(records) == {str(n) for n in profile_feedback.ROWS}, "grid")
    groups, losses, wins, history = [], [], [], []
    for n in profile_feedback.ROWS:
        tiles = [_tiles(n, table.tolist()) for table in profile_panel.cases(n)]
        group, times, earlier = [], {}, {}
        for record, (block, order, arm, _) in zip(
            records[str(n)], profile_repeat._schedule(), strict=True
        ):
            _need(
                record["block"] == block
                and record["arm"] == arm
                and record["mode"] == profile_repeat.MODE
                and len(record["timings"]) == 3,
                "schedule",
            )
            times[arm] = [item["us"] for item in record["timings"]]
            if arm != "AA":
                continue
            for case in range(3):
                samples = {key: values[case] for key, values in times.items()}
                trace = _trace(samples)
                med = trace["medians"]
                gain = 1 - med["B"] / min(med["A"], med["AA"])
                entry = {
                    "rows": n,
                    "block": block,
                    "order": list(order),
                    "case": case,
                    "gain": gain,
                }
                group.append(dict(entry, **med))
                history.append(dict(entry, samples=samples, tiles=tiles[case], **trace))
                if order == profile_feedback.ORDERS[0]:
                    earlier[block, case] = trace
                if gain > 0:
                    wins.append(trace)
                    continue
                _need(order == profile_feedback.ORDERS[1], "reversed loss")
                other = earlier[block, case]
                _need(
                    trace["above_both"] > 20
                    and other["above_both"] == 0
                    and tiles[case]["live"] < tiles[case]["padded"],
                    "no recurring slow series on partial tiles",
                )
                losses.append(
                    dict(
                        entry,
                        **trace,
                        reversed_above=other["above_both"],
                        tiles=tiles[case],
                    )
                )
            times.clear()
        groups.append(group)
    # Bind the derived series back to the exact replayed medians and schedule.
    _need(
        sha(encode(groups)) == advice["cells_sha256"]
        and len(history) == 198
        and len(losses) == advice["losses"]
        and advice["ties"] == 0
        and wins,
        "feedback mismatch",
    )
    return {
        "plan": plan,
        "historical_mode": profile_repeat.MODE,
        "cells": history,
        "losses": losses,
        "max_above_in_wins": max(r["above_both"] for r in wins),
        "max_streak_in_wins": max(r["longest"] for r in wins),
        "hypothesis": MODE,
        "device_measurements": 0,
        "serving_authorized": False,
        "g2": False,
    }


def replay(archive, digest, store, previous):
    """Revalidate the entire archive and negative memory before reading any series."""
    advice = profile_feedback.replay(archive, digest, store, previous, restart=True)
    data = generation_bundle._read(Path(archive), 32 << 20)
    _need(sha(data) == digest == advice["scope"]["receipt"], "receipt drift")
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        receipt = json.loads(
            bundle.read("receipt.json"), object_pairs_hook=paired_watch._unique_pairs
        )
    return _diagnose(receipt["observations"], advice)


def _check_ptx(ptx):
    """Check the two phases in the compiler output of the isolated SM86 kernel."""
    name = ".entry " + SYMBOL.removeprefix(".text.")
    _need(
        ptx.count(name) == 1
        and ".target sm_86" in ptx
        and ".extern .shared .align 16 .b8 im_stage_data[];" in ptx,
        "SM86 entry",
    )
    body = ptx.split(name)[1].split(".entry ")[0]
    events = []
    mma = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
    for line in body.splitlines():
        instruction = line.strip()
        if instruction.startswith(
            ("cp.async", "bar.sync", "mma.sync", "setp.eq.s32 dead,")
        ):
            events.append(instruction.split()[0])
    phase = [
        "setp.eq.s32",
        "cp.async.cg.shared.global",
        "cp.async.commit_group;",
        "cp.async.wait_group",
        "bar.sync",
        *([mma] * 4),
        "bar.sync",
    ]
    _need(
        events == phase * 2
        and body.count(", 16, dead;") == 2
        and body.count("cp.async.wait_group 0;") == 2,
        "PTX phase order",
    )
    interval = body.split("cp.async.commit_group;", 1)[1].split(
        "cp.async.wait_group", 1
    )[0]
    _need("ld.global" in interval, "missing X loads")
    return {"phases": 2, "barriers": 4, "mma": 8, "ptx": sha(ptx.encode())}


def _code(native):
    sections = profile_mmq._code(native, 8)
    code = sections.pop(SYMBOL, None)
    _need(
        sha(encode(sections))
        == "affdbc28588d5b25f66f8287cd79bbcadfe1f0ec9c2aa2f0acaf1c454c956402"
        and code
        and code not in {*sections.values(), PARENT_CODE, profile_y_copy.PREVIOUS},
        "changed stock code or missing innovation",
    )
    return code


def build(archive, digest, store, previous, tree, destination, *, libraries=None):
    """Compile and run the pinned --host oracle only. Never invoke the GPU path."""
    diagnosis = replay(archive, digest, store, previous)
    compiler, objcopy = shutil.which("nvcc"), shutil.which("objcopy")
    _need(compiler and objcopy, "missing build tools")
    headers = layout_lab._headers(Path(tree))
    parent = profile_y_copy.specialize(
        profile_fixed.generate(headers[layout_lab.TARGET])
    )
    candidate = specialize(parent)
    program = worker()
    _need(
        sha(program)
        == "0d46abca1c6ea8586c0c3c78508a9f88cbdfba474dd052a71511a34219e8d739"
        and sha(candidate)
        == "a23081c07a739b572b563fde6985488ee40a5afeb8061ffaa8993dd6db53efef",
        "unexpected worker or generated header",
    )
    root = Path(destination).absolute()
    _need(root.resolve() == root, "destination")
    root.mkdir(mode=0o700, exist_ok=False)
    headers[layout_lab.TARGET] = candidate
    for name, body in headers.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    (root / "panel.cu").write_bytes(program)
    (root / "historical.json").write_bytes(encode(diagnosis))
    flags = [Path(compiler).resolve(), *layout_lab.SERVICE_FLAGS, "panel.cu"]
    layout_lab._run([*flags, "--ptx", "-o", "panel.ptx"], root, timeout=120)
    schedule = _check_ptx((root / "panel.ptx").read_text())
    layout_lab._run([*flags, "--cubin", "-o", MODE + ".cubin"], root, timeout=120)
    native = (root / (MODE + ".cubin")).read_bytes()
    target = _code(native)
    layout_lab._run([*flags, "-o", MODE], root, timeout=120)
    layout_lab._run(
        [
            Path(objcopy).resolve(),
            "-O",
            "binary",
            "--only-section=.nv_fatbin",
            MODE,
            MODE + ".fatbin",
        ],
        root,
    )
    embedded = profile_y_copy._embedded(
        (root / (MODE + ".fatbin")).read_bytes(), native
    )
    fixtures = {}
    for n in profile_feedback.ROWS:
        inputs = profile_panel.payload(n)
        host = layout_lab._run(
            [root / MODE, "--host"], root, payload=inputs, libraries=libraries
        )
        _need(host == (Path(previous) / f"{n}.host").read_bytes(), "host drift")
        profile_panel.numerical(n, host)
        fixtures[str(n)] = {"input": sha(inputs), "host": sha(host)}
    result = {
        "mode": MODE,
        "diagnosis": sha(encode(diagnosis)),
        "plan": diagnosis["plan"],
        "header": sha(candidate),
        "worker": sha(program),
        "binary": sha((root / MODE).read_bytes()),
        "schedule": schedule,
        "embedded_cubin": embedded,
        "device_code": target,
        "fixtures": fixtures,
        "device_measurements": 0,
        "serving_authorized": False,
        "g2": False,
    }
    (root / "compile-only.json").write_bytes(encode(result))
    return result
