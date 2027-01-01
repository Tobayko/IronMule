"""Join the two independent interventions at a single verified host decision."""

from __future__ import annotations

import sys
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import expert_fold_build as base
from . import expert_fold_cross as cross
from .dream_match import need

gen = base.gen
code = gen.parent
MODES = ("fold_adjacent", "fold_trained")


def source(files, mode, rule):
    need(mode in MODES, "placement mode")
    raw = files[code.PRODUCER]
    host = files[code.DISPATCH]
    plain = code.generate(raw, host, code.ADJACENT)
    unit = plain if mode == "fold_adjacent" else cross.placement.change(plain.decode(), rule).encode()
    text = unit.decode()
    start, stop = "namespace im_order {", "} // namespace im_order"
    private = text[text.index(start):text.index(stop) + len(stop)]
    return combine(files, private)


def combine(files, private):
    """Tie both the producer and its consumer to the same decision."""
    folded = gen.generate(files, "fold").decode()
    include = '#include "mmid.cuh"'
    body = code._once(folded, include, include + "\n" + private)
    mapper = code.LAUNCH.replace("ne11, J_best,", "ne11, im_width,")
    change = mapper.replace("ggml_cuda_launch_mm_ids_helper(", "im_order::launch_mm_ids_helper<8>(")
    dispatch = "        if (im_fold) {\n    " + change + "\n        } else {\n    " + code.LAUNCH + "\n        }"
    result = code._once(body, mapper, dispatch)
    need(result.count("if (im_fold)") == 2 and result.count("im_order::launch_mm_ids_helper<8>") == 1
         and result.count(code.LAUNCH) == 1, "wrong fallback")
    return result.encode()


def scalar(files, mode, rule):
    """Execute the very same write indices used by the private mapper."""
    need(mode in MODES, "placement mode")
    loop = code.loop(files[code.PRODUCER], code.ADJACENT)
    if mode == "fold_trained":
        loop = cross.placement.change(loop, rule)
    private = """static void packed(Checked &tile_spec, Divisor tile_width, int expert,
                   int nex_prev, int n_dumped, int n_tokens) {
    using std::min;
    (void)n_tokens;
""" + loop + "\n}\n"
    text = base.harness(files).decode()
    key = "static int arithmetic(int live)"
    text = code._once(text, key, private + key)
    original = "original(target, {j}, e, pos, counts[e], n);"
    return code._once(text, original, "if (fold && arm) " + original.replace("original", "packed")
                      + "\n            else " + original).encode()


def build(tree, destination, *, parity=False, subset=False):
    need(not (parity and subset), "ambiguous folding strategy")
    files, nvcc, cxx, run = base.tools.workspace(tree, destination)
    policy = None if parity or subset else cross.rule()
    rows = base.samples() + list(cross.synthetic())
    modes, host, unit = MODES, scalar, source
    if parity or subset:
        from . import expert_fold_parity as other

        rows += other.fresh()
        if subset:
            from . import expert_fold_subset as other

            rows += other.fresh()
        modes, host, unit = (other.ARM,), other.scalar, other.source
    data = base.cases(rows)
    record = {"inputs": sha(data), "training": cross.placement.PLAN, "compiler": base.tools.TOOLS,
              "cxx": base.tools.CXX, "arms": {}, "linked": False, "invoked": False, **base.maps.study.DENY}
    if parity or subset:
        record["training"] = None
    for mode in modes:
        program = host(files, mode, policy)
        counts, t1, t2 = base.tools.sanitize(destination, cxx, run, program, data, base.FIELDS)
        need(counts["assignments"] == 6 * 511 + len(rows) and counts["original_lanes"] == counts["candidate_lanes"],
             "scalar coverage")
        print(mode, counts, flush=True)
        body = unit(files, mode, policy)
        path = base.OUTPUT
        name = mode + ".o"
        (destination / path).write_bytes(body)
        flags = base.tools.compile_flags(gen.MACRO, path, name)
        out, ns = run([nvcc, *flags])
        image = (destination / name).read_bytes()
        (destination / (mode + ".log")).write_bytes(out.stderr)
        need(not out.stdout and out.stderr.count(b"Compiling entry function") == 2, "wrong specialization count")
        record["arms"][mode] = {
            "program": sha(program), "host_build_ns": t1, "host_test_ns": t2, "check": counts,
            "source": sha(body), "object": sha(image), "bytes": len(image), "compile_ns": ns, "flags": flags,
            "log": sha(out.stderr),
        }
        print(mode, sha(image), flush=True)
    if not (parity or subset):
        need(record["arms"][MODES[0]]["check"] == record["arms"][MODES[1]]["check"], "work drift")
    with (destination / "build.json").open("xb") as file:
        file.write(encode(record))


if __name__ == "__main__":
    need(len(sys.argv) == 3 or len(sys.argv) == 4 and sys.argv[3] in ("--parity", "--subset"), "build arguments")
    build(*map(Path, sys.argv[1:3]), parity=sys.argv[3:] == ["--parity"], subset=sys.argv[3:] == ["--subset"])
