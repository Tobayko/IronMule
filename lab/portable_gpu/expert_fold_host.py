"""Offline test of the actual emitted loads and launch wrapper on CPU.

CUDA arithmetic, warp scheduling, barriers and the final activation are
outside this test. Only input selection and bounded integer dot products
are executed. Verification of PTX is static.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_dispatch_host as old
from . import dream_tile_build as tile
from . import expert_fold_check as checks
from .dream_match import need

base = checks.base
gen = base.gen
once = gen.parent._once
PIN = "84603474012a3914ea9a836d2e01d6db7a717929185209374d04810c100de558"
FIELDS = ("cases", "empty", "lane_calls", "active_words", "zero_words", "integer_dots")
FAULTS = ("stride", "mask", "split")


def instrument(header):
    raw = Path(__file__).with_name("expert_fold_host.cpp").read_bytes()
    need(sha(raw) == PIN, "host instrument")
    body = gen.consumer(header, "fold")
    kernel = body.index("template<int J>\n__launch_bounds__")
    start = body.index(gen.tile._T)
    declaration = body[start:body.index("{", start) + 1]
    copies = body.split("            const int * by0 = ")[1:]
    need(len(copies) == 2, "wrong K copy count")
    source = raw.decode()
    prelude = old.PRELUDE.split("static int y_base")[0]
    for key, text in (("PRELUDE", prelude), ("DECLARATION", declaration), ("WRAPPER", body[kernel:])):
        source = once(source, "// " + key, text)
    for name, copy in zip(("FIRST", "SECOND"), copies, strict=True):
        load = "const int * by0 = " + copy.split("\n        }\n")[0]
        need(gen.tile._MASKED in load, "changed mask")
        source = once(source, "// " + name, "{\n" + load + "\n    }")
    return source.encode()


def faulty(raw, fault):
    text = raw.decode()
    if fault == "split":
        return once(text, "if (live <= 8)", "if (live < 8)").encode()
    need(fault in ("stride", "mask"), "unknown fault")
    old, new = (("row_stride, ncols, 512", "row_stride, ncols+1, 512") if fault == "stride" else
                ("v < 9 * tile_y_j_sup ?", "v < 9 * J ?"))
    need(text.count(old) == 2, "mutation scope")
    return text.replace(old, new).encode()


def compile_host(tree, folder):
    files, nvcc, cxx, run = base.tools.workspace(tree, folder)
    program = instrument(files[gen.parent.layout_lab.TARGET])
    counts, t1, t2 = base.tools.sanitize(folder, cxx, run, program, b"", FIELDS)
    need(counts["integer_dots"] * 288 == counts["active_words"]
         and counts["lane_calls"] == (counts["cases"] - counts["empty"]) * 2048,
         "incomplete dispatch")
    print(counts, flush=True)
    evidence = {"compiler": base.tools.TOOLS, "cxx": base.tools.CXX,
                "program": sha(program), "host_build_ns": t1, "host_test_ns": t2, "check": counts,
                "negative": {}, "ptx": {}, "gpu_execution": False, **base.maps.study.DENY}
    # The three deliberate faults are assertion failures. Other exits,
    # including a timeout, do not count as successful detections.
    for fault in FAULTS:
        broken = faulty(program, fault)
        (folder / "fault.cpp").write_bytes(broken)
        run([cxx, "-std=c++20", "-O1", "-fno-pie", "-no-pie", "-fsanitize=address,undefined",
             "-fno-sanitize-recover=all", "fault.cpp", "-o", "fault"])
        p = subprocess.run(["./fault"], input=b"", capture_output=True, timeout=60, cwd=folder,
                           env={"HOME": str(folder), "PATH": os.defpath, "LC_ALL": "C", "TMPDIR": str(folder)})
        need(p.returncode == -signal.SIGABRT and b"Assertion" in p.stderr and not p.stdout,
             "expected assertion on changed consumer")
        evidence["negative"][fault] = {"program": sha(broken), "asserted": True}
    for mode in ("wide", "fold"):
        raw = gen.generate(files, mode)
        (folder / base.OUTPUT).write_bytes(raw)
        name = mode + ".ptx"
        flags = base.tools.compile_flags(gen.MACRO, base.OUTPUT, name)
        flags[flags.index("-c")] = "--ptx"
        _, duration = run([nvcc, *flags])
        ptx = (folder / name).read_bytes()
        symbol = tile.gen.SYMBOL.removeprefix(".text.").encode()
        # Apply the existing checker only to the single, renamed entry.
        need(ptx.count(b".entry ") == 1 and ptx.count(b".entry " + checks.ENTRY.encode() + b"(") == 1,
             "misidentified PTX")
        counters = tile.instructions(ptx.replace(checks.ENTRY.encode(), symbol),
                                     "masked8" if mode == "fold" else "masked16")
        evidence["ptx"][mode] = {"source": sha(raw), "ptx": sha(ptx), "flags": flags,
                                 "compile_ns": duration, "ops": counters}
        print(mode, counters, flush=True)
    with (folder / "host.json").open("xb") as file:
        file.write(encode(evidence))


if __name__ == "__main__":
    need(len(sys.argv) == 3, "host arguments")
    compile_host(*map(Path, sys.argv[1:]))
