"""Check the released CPU binary without loading or running native code.

Count static call sites and vector instructions in one depth iteration.
The central loop has no inside back edge, external calls or conditional
arms. Extrapolations below assume complete traversals. They are neither
a sampled instruction trace nor a cache or elapsed time measurement.
"""

import re
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_compact_archive as arch
from .dream_match import need

audit = arch.audit
EXPECTED = "6d3bcf7030c7915d0cfacf58f475381c382547a419d88f786ad6146124d9c477"
NAMES = tuple("cpw_" + sha(encode(["compact", v]))[:16] for v in audit.PROGRAMS)


def _kernel(entry, kind, arm, opcode):
    source = entry["source"]
    nr, pairs = divmod(opcode, 16)
    cache = audit.PROGRAMS[arm - 1]["cache_offset"]
    loops = []
    for pc, line in source:
        op, *args = line.split()
        if op != "jne":
            continue
        target = int(args[0], 16)
        body = [inst for a, inst in source if target <= a <= pc]
        if body and any(s.startswith("vfmadd") for s in body):
            loops.append((target, body))
    need(len(loops) == 1, "unknown dot-product loop")
    start, body = loops[0]
    need(
        all(not s.startswith(("call", "j", "ret")) for s in body[:-1]),
        "divergent depth loop",
    )
    calls = Counter(s.split()[0] for s in body)
    fmadd = sum(n for s, n in calls.items() if re.fullmatch(r"vfmadd[123]{3}ps", s))
    dots = calls["vpdpbusd"]
    need(
        fmadd == nr * pairs and dots == fmadd + (0 if cache else pairs),
        "incorrect dot product",
    )
    accesses = [s for s in body if "rsp" in s or "rbp" in s]
    need(
        all(
            re.fullmatch(r"vmovdqa32\s+zmm\d+,ZMMWORD PTR \[rsp-0x40\]", s)
            for s in accesses
        )
        and bool(accesses) == (not cache),
        "unexpected stack reference",
    )
    # Identify an invariant stack slot rather than guessing that accumulators spill.
    if accesses:
        before = [s for a, s in source if a < start]
        writes = [
            s for s in before if s.startswith("vmovdqa32 ZMMWORD PTR [rsp-0x40],")
        ]
        need(
            len(writes) == 1 and any(s.endswith(",0x80808080") for s in before),
            "unexpected stack initializer",
        )
    return {
        "shape": kind,
        "arm": arm,
        "opcode": opcode,
        "bytes": entry["length"],
        "instructions": len(body),
        "fmadd": fmadd,
        "dpbusd": dots,
        "stack_reads": len(accesses),
    }


def verify(image):
    need(sha(image) == EXPECTED, "unsealed disassembly")
    data = audit.unpack(image)
    need(data["library"] == arch.BINS[1], "unknown release")
    kernels = {}
    drivers = {}
    storage = {}
    seen = set()
    cold = 0
    for entry in data["blocks"]:
        pc = entry["pc"]
        size = entry["length"]
        symbol = entry["symbol"]
        header = re.fullmatch(
            r"im_bank([01])::(storage|cpw_[a-f0-9]{16})(?:_tile(\d+))?(?:\(.*\)(?: \[clone [^]]+\])?)?",
            symbol,
        )
        need(header and pc not in seen and size > 0, "invalid bank symbol")
        seen.add(pc)
        kind = int(header[1])
        if header[2] == "storage":
            need(
                not entry["source"]
                and kind not in storage
                and size == 2 * audit.SHAPES[kind][0] * (4 * 36 + 160 * 136),
                "wrong allocation",
            )
            storage[kind] = size
            continue
        source = entry["source"]
        need(
            source
            and source[0][0] == pc
            and all(pc <= addr < pc + size for addr, _ in source),
            "unbounded symbol",
        )
        arm = NAMES.index(header[2]) + 1
        if header[3] is not None:
            opcode = int(header[3])
            kernels[pc] = _kernel(entry, kind, arm, opcode)
        elif symbol.endswith("[clone .cold]"):
            cold += size
        else:
            need((kind, arm) not in drivers, "repeated driver")
            drivers[kind, arm] = entry
    need(
        len(kernels) == 64 and len(drivers) == 16 and len(storage) == 2,
        "incomplete release",
    )
    reached = set()
    programs = []
    for (kind, arm), entry in sorted(drivers.items()):
        targets = Counter()
        dispatch = {}
        for _, inst in entry["source"]:
            if "_tile" not in inst:
                continue
            need(inst.startswith("call "), "nonlocal dispatch")
            target = int(inst.split()[1], 16)
            row = kernels[target]
            op = row["opcode"]
            need(
                row["shape"] == kind and (row["arm"] - 1) // 2 == (arm - 1) // 2,
                "wrong shape or bank",
            )
            reached.add(target)
            targets[op] += 1
            need(dispatch.setdefault(op, target) == target, "ambiguous dispatch")
        expected = {q[0]: 4 // (q[0] // 16) for q in audit.covers(arm) if q}
        need(dict(targets) == expected, "call site mismatch")
        cases = []
        for n in audit.WIDTHS:
            k, m, count = audit.SHAPES[kind]
            ops = audit.covers(arm)[(n + 1) // 2]
            # One depth step per block, two worker halves. Shared tails
            # are charged once for each invocation, not once per symbol.
            counts = {
                key: count
                * k
                * (m // 4)
                * sum(expected[op] * kernels[dispatch[op]][key] for op in ops)
                for key in ("fmadd", "dpbusd", "stack_reads", "instructions")
            }
            fmadd = counts["fmadd"]
            need(fmadd == m * k * count * ((n + 1) // 2), "missing pair")
            cases.append({"width": n, **counts})
        programs.append(
            {
                "arm": arm,
                "shape": kind,
                "bytes": entry["length"],
                "calls": sum(targets.values()),
                "cases": cases,
                "tiles": [kernels[addr] for _, addr in sorted(dispatch.items())],
            }
        )
    need(reached == set(kernels), "unreachable kernel")
    return {
        "binary": data["library"],
        "static_only": True,
        "adopt": False,
        "unique_tiles": len(kernels),
        "shared_dispatch_entries": sum(len(r["tiles"]) for r in programs)
        - len(kernels),
        "text_bytes": cold
        + sum(x["bytes"] for x in kernels.values())
        + sum(x["bytes"] for x in programs),
        "two_worker_storage": [storage[i] for i in (0, 1)],
        "programs": programs,
        "kernels_loading_stack": sum(t["stack_reads"] > 0 for t in kernels.values()),
    }
