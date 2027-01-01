"""Offline checker. No linker, GPU access, installer, lease or promotion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import expert_fold_cuda as gen
from . import expert_fold_maps as maps
from . import expert_order_build as tools
from .dream_match import need

ROOT = Path(__file__).with_name("results")
FOLD_MAPS = ROOT / "q4k-expert-fold-maps-20270101.json"
FOLD_PIN = "9ea39a2308244b69119d464f246a5302a020f045fe37361778c58d1a41351b35"
CXX_PIN = "1cb31d6aba1ff220cfe9e6f8b31b135f041ab8137ec9bfeef68ecbe275635796"
FIELDS = ("assignments", "columns", "original_tiles", "candidate_tiles", "original_lanes", "candidate_lanes",
          "wide_lanes", "maps_reduced")
OUTPUT = "src/ggml-cuda/fold.cu"


def samples():
    def read(path, pin):
        need(path.is_file() and not path.is_symlink() and path.stat().st_size < 1 << 20, "map size")
        raw = path.read_bytes()
        need(sha(raw) == pin, "map identity")
        return json.loads(raw)
    groups = read(ROOT / "q4k-expert-order-maps-20270101.json", tools.GROUPS)
    return list(maps.rows(groups, read(FOLD_MAPS, FOLD_PIN)))


def cases(rows):
    return "".join(" ".join(map(str, row)) + "\n" for _, row in rows).encode()


def harness(files):
    source = Path(__file__).with_name("expert_fold.cpp").read_bytes()
    need(sha(source) == CXX_PIN, "fold harness")
    control = tools.cpu_source(files[gen.parent.PRODUCER]).decode().split("static void adjacent(")[0]
    expr = "live <= 8"
    need(gen.consumer(files[gen.parent.layout_lab.TARGET], "fold").count("if (" + expr + ")") == 1,
         "unexpected width selection")
    text = gen.parent._once(source.decode(), "// UPSTREAM", control)
    text = gen.parent._once(text, "// GRID", gen.PREDICATE)
    return gen.parent._once(text, "/* NARROW */", expr).encode()


def build(tree, destination):
    files, nvcc, cxx, run = tools.workspace(tree, destination)
    rows = samples()
    replay = cases(rows)
    program = harness(files)
    counts, t1, t2 = tools.sanitize(destination, cxx, run, program, replay, FIELDS)
    need(counts["assignments"] == 6 * 511 + len(rows) and counts["original_lanes"] == counts["candidate_lanes"]
         and counts["wide_lanes"] > counts["original_lanes"] and counts["maps_reduced"] > 0,
         "incomplete scalar checks")
    print("scalar", counts, flush=True)
    record = {
        "compiler": tools.TOOLS, "cxx": tools.CXX, "groups": tools.GROUPS, "maps": FOLD_PIN,
        "program": sha(program), "inputs": sha(replay), "check": counts,
        "host_build_ns": t1, "host_test_ns": t2, "arms": {}, "linked": False, "invoked": False,
        **maps.study.DENY,
    }
    for mode in gen.MODES:
        raw = gen.generate(files, mode)
        (destination / OUTPUT).write_bytes(raw)
        name = mode + ".o"
        flags = tools.compile_flags(gen.MACRO, OUTPUT, name)
        out, ns = run([nvcc, *flags])
        image = (destination / name).read_bytes()
        (destination / (mode + ".log")).write_bytes(out.stderr)
        need(image.startswith(b"\x7fELF") and not out.stdout and
             (gen.ENTRY.encode() in out.stderr) == (mode != "original"), "private CUDA dispatch")
        record["arms"][mode] = {
            "source": sha(raw), "object": sha(image), "bytes": len(image), "compile_ns": ns, "flags": flags,
            "log": sha(out.stderr),
        }
        print(mode, sha(image), flush=True)
    with (destination / "build.json").open("xb") as file:
        file.write(encode(record))


if __name__ == "__main__":
    need(len(sys.argv) == 3, "build arguments")
    build(*map(Path, sys.argv[1:]))
