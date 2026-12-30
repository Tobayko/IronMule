"""Replay the closed integer prefixes of ten specific SM86 readers.

This is a restricted static interpreter, not a way of loading a device
image. No instruction other than the verified addressing subset is used.
"""

import re
from collections import Counter

from ironmule import expert_probe as probe
from ironmule import expert_tiles as tiles
from ironmule._experience_store import encode, sha

from . import dream_pairs482_image as original
from . import dream_pairs483_image as guarded
from .dream_match import need

PINS = {
    "pj8x0": [
        10,
        "541c6b46b4b8091f7e16d68b5c2bb1ed6e5403ffff26d9a58aa190ce54f37a96",
        "52144160dbaddba6ab71d54fd0cd1c0f8d87fe8f5f40ab35ef5bb7450e273b14",
    ],
    "ag": [
        74,
        "7ab8e14c4fe3b9a2aacb10557c1c20d0f1a000a7002514ffb182cf5fcb1dfde8",
        "7e92d3725361c2548a5c4ee2e6782ae262b1c8ce106d92016bce98863d7c424b",
    ],
    "wg": [
        82,
        "39fbdc4c2036c7e63eef2b10a7c7940c27c1f2d3bc06b3c71588a08396e189f5",
        "18060cc1bbd443c4e3adddea6e24d6647586f7a0231e43b39a22fc48373509cc",
    ],
    "tg": [
        28,
        "c5e5a747b5adefe30760638bf06cc6a9a1fe0079ee6606361bd94fa83f89d255",
        "cc8192d79dbce665406feb4f6fa2ed526ea6dc27bc630be06c0bcedb74793153",
    ],
    "cap": [
        74,
        "17bbb9dd11c54bfe8779ae048655c2cffc7f2fcf30ed80723e103ddf9b6284cb",
        "43b13a4580cd8189aab30c9d8c6561ae0ed4a2a2efd75338533ce937d8e85eef",
    ],
    "cwp": [
        82,
        "1da1ad14af05ffb99c25f290bf214930e411604214eb61558668aa39b9251644",
        "eefcdff23c970d9460ab9bc86a7806811141d12bbc205da93d556d2bc275d4e1",
    ],
    "ctp": [
        28,
        "89cd4564da230be89aa09378504ed27ebfdbc20639315e934652949693582878",
        "24f79391e601e6af1814ed23c184f289905373fd5d29c54056d31647e638b595",
    ],
    "cag": [
        76,
        "62d54079928f63afb8d87ab31343f9e76fb0f1f85fd4c0932ce11053749c7d64",
        "980806aa9f5b75a81d0b84b71d103e5a25c5966b10c7560b2244b2059d172aca",
    ],
    "cwg": [
        84,
        "8c4563d3289515c27dc95de1009611c4c6ad1b6eec9268e0a6f39111b164b681",
        "5bd9bd4105ac73a6614e55e1dd9f562e8025f151e42f72ce29248c0872b78107",
    ],
    "ctg": [
        30,
        "65c861a0dffa774d65604d767d59455db5256a81ebbd0e7126d473558ffde0cd",
        "5cb1229a1b24cb6637cbe862258f60bcf1998ac95d939f0ae0d3e057e688e135",
    ],
}
BASE = "pj8x0"
TABLE = "c[0x0][0x180]"
COLUMNS = "c[0x0][0x190]"
PLACE = 0x100100000
MASK = (1 << 32) - 1
MEMORY = re.compile(r"\[R(\d+)\.64(?:\+(0x[0-9a-f]+))?\]")


def decode(arm, report, raw):
    need(arm in PINS and report["image"]["unit"] == arm, "different prefix")
    stop, listing, body = PINS[arm]
    meta = report["image"]
    need(
        sha(raw) == listing == report["listing"] and body == meta["code"],
        "changed reader",
    )
    source = (guarded.parse if arm.startswith("c") else original.parse)(raw, meta)
    records = source[:stop]
    thread = [
        (i, x)
        for i, (_, _, args) in enumerate(records)
        for x in args
        if x.startswith("SR_TID.")
    ]
    # Every active lane follows the same path except a single predicate
    # on threadIdx.x. Validate the entire use set before compressing lanes.
    if "w" in arm:
        need(thread == [(12, "SR_TID.X")], "unknown lane dependence")
        register = records[12][2][0]
        used = [
            i
            for i, (_, _, args) in enumerate(records)
            if any(re.search(r"\b" + register + r"\b", s) for s in args)
        ]
        need(
            used == [12, 14]
            and records[14] == ("", "ISETP.NE.AND", ["P0", "PT", register, "RZ", "PT"])
            and records[15] == ("@P0", "BRA", ["0x4e0"])
            and records[78] == ("", "BSYNC", ["B0"]),
            "not a warp leader",
        )
    else:
        need(not thread, "lane dependent probe")
    need(records[8] == ("@!P0", "EXIT", [""]), "different empty branch")
    if arm != BASE:
        paired = arm.endswith("g")
        need(
            records[-2][0] == ""
            and records[-2][1] == ("ISETP.NE.AND" if paired else "ISETP.GT.AND")
            and records[-2][2][3] == ("RZ" if paired else COLUMNS),
            "lost decision",
        )
        need(
            records[-1][:2] == (("@!P0", "BRA") if paired else ("@P0", "EXIT")),
            "missing release path",
        )
    operations = []
    for i, (pred, op, args) in enumerate(records):
        if op == "LDG.E.CONSTANT":
            m = MEMORY.fullmatch(args[1])
            need(m is not None, "unknown memory reference")
            args = [args[0], "R" + m[1], "R" + str(int(m[1]) + 1), int(m[2] or "0", 0)]
        if op == "BRA":
            offset = int(args[-1], 0)
            need(
                offset % 16 == 0 and i < offset // 16 < len(source),
                "invalid control flow",
            )
            args = [*args[:-1], offset // 16]
        operations.append((pred[1:], op, tuple(args)))
    return tuple(operations)


def signed(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def execute(program, index, table, cols, lane, broadcast):
    values = {"RZ": 0, "PT": True, COLUMNS: cols}
    pc = 0
    trace = 0
    reads = []
    choice = 0
    stop = len(program)

    def val(x):
        if x in values:
            return values[x]
        if x.startswith("-R"):
            return (-values[x[1:]]) & MASK
        return int(x, 0) & MASK

    def flag(x):
        return not values[x[1:]] if x.startswith("!") else values[x]

    need(
        0 < stop <= 96
        and type(lane) is int
        and 0 <= lane < 32
        and 0 <= index < len(table),
        "prefix bound",
    )
    while pc < stop:
        pred, op, a = program[pc]
        trace |= 1 << pc
        pc += 1
        if pred and not flag(pred):
            continue
        d = a[0]
        if op == "EXIT":
            need(pc == 9, "unexpected diagnostic exit")
            return -1, False, trace, tuple(reads)
        if op == "BRA":
            if len(a) == 1 or flag(d):
                need(type(a[-1]) is int and a[-1] >= pc, "non-forward branch")
                pc = a[-1]
        elif op == "S2R":
            need(a[1] in ("SR_CTAID.X", "SR_TID.X"), "different launch")
            values[d] = index if a[1] == "SR_CTAID.X" else lane
        elif op == "IMAD.MOV.U32":
            need(a[1:3] == ("RZ", "RZ"), "different move")
            if a[3] != "c[0x0][0x28]":
                values[d] = val(a[3])
        elif op in ("IMAD.WIDE", "IMAD.WIDE.U32"):
            need(a[3] == TABLE and val(a[2]) == 16, "wrong descriptor stride")
            addr = PLACE + val(a[1]) * 16
            values[d] = addr & MASK
            values["R" + str(int(d[1:]) + 1)] = addr >> 32
        elif op == "LDG.E.CONSTANT":
            addr = (val(a[2]) << 32) + val(a[1]) + a[3] - PLACE
            need(0 <= addr < 16 * len(table) and addr % 4 == 0, "unbound descriptor")
            values[d] = table[addr // 16][(addr % 16) // 4]
            reads.append((pc - 1, addr))
        elif op.startswith("ISETP."):
            need(a[1] == "PT" and a[4].lstrip("!") in values, "unknown condition")
            v, w = val(a[2]), val(a[3])
            if ".U32." not in op:
                v, w = signed(v), signed(w)
            relation = op.split(".")[1]
            test = {"GT": v > w, "GE": v >= w, "EQ": v == w, "NE": v != w, "LT": v < w}[
                relation
            ]
            need(op.endswith((".AND", ".OR")), "invalid conjunction")
            values[d] = (
                (test and flag(a[4])) if op.endswith(".AND") else (test or flag(a[4]))
            )
            if pc == stop - 1 and stop > 10:
                choice = v
        elif op == "IADD3":
            values[d] = (val(a[1]) + val(a[2]) + val(a[3])) & MASK
        elif op == "IMAD.IADD":
            need(a[2] == "0x1", "unexpected product")
            values[d] = (val(a[1]) + val(a[3])) & MASK
        elif op in ("SHF.R.S32.HI", "SHF.R.U32.HI"):
            need(a[1] == "RZ" and a[2] in ("0x1f", "0x3"), "unexpected shift")
            x = val(a[3])
            values[d] = ((signed(x) if op == "SHF.R.S32.HI" else x) >> val(a[2])) & MASK
        elif op == "LEA.HI":
            # The only legal uses here follow an arithmetic sign shift
            # on a nonnegative dividend that is divided by eight.
            need(
                a[3:] == ("RZ", "0x3") and val(a[1]) == 0 and signed(val(a[2])) >= 0,
                "unhandled signed address",
            )
            values[d] = val(a[2])
        elif op == "LOP3.LUT":
            need(
                a[3] == "RZ" and a[5] == "!PT" and a[4] in ("0xc0", "0x33"),
                "unmodeled bit operation",
            )
            values[d] = val(a[1]) & val(a[2]) if a[4] == "0xc0" else MASK ^ val(a[2])
        elif op == "SEL":
            values[d] = val(a[1] if flag(a[3]) else a[2])
        elif op == "SHFL.IDX":
            need(
                d == "PT" and a[1] == a[2] and a[3:] == ("RZ", "0x1f"),
                "wrong lane broadcast",
            )
            values[a[1]] = broadcast if lane else val(a[2])
        else:
            need(
                (op, a)
                in (
                    ("BSSY", ("B0", "0x4f0")),
                    ("BSYNC", ("B0",)),
                    ("ULDC.64", ("UR6", "c[0x0][0x118]")),
                ),
                "unexpected prefix operation",
            )
    return (
        choice,
        pc == stop and stop > 10 and program[-1][1] == "BRA",
        trace,
        tuple(reads),
    )


def canonical(counts):
    layout = tiles.assign(counts, probe.PAIR)
    table = []
    codes = []
    for i, (entry, group) in enumerate(zip(layout.table, layout.members, strict=True)):
        if len(group) == 2:
            _, lo, hi = layout.table[group[1]]
            code = hi - lo + (8 if i == group[1] else 0)
        else:
            code = 0 if group else -1
        table.append((*entry, 0x4800 + code if code > 0 else 0))
        codes.append(code)
    return table, codes


def replay(arm, program, table, codes, n):
    need(
        arm in PINS
        and len(program) == PINS[arm][0]
        and len(table) == len(codes) == n + 256,
        "shape",
    )
    warps = tiles.WARPS * tiles.GRID_Y
    lane_words = issued = loads = 0
    singles = paired = empty = 0
    counts = Counter()
    for i, expected in enumerate(codes):
        ref = expected if arm != BASE else min(0, expected)
        choice, group, run, reads = execute(program, i, table, n * 8, 0, None)
        need(
            choice == ref and group == (arm.endswith("g") and expected > 0),
            "different branch",
        )
        demand = len(reads) * 32
        if "w" in arm and expected >= 0:
            rest, branch, path, other = execute(program, i, table, n * 8, 1, choice)
            need(
                rest == choice
                and branch == group
                and not (path & ~run)
                and other == reads[:3],
                "unverified lane broadcast",
            )
            demand = len(reads) + 31 * len(other)
        need(
            len(reads) >= 2 and len({pc for pc, _ in reads}) == len(reads),
            "invalid load path",
        )
        counts[choice] += 1
        if choice < 0:
            empty += 1
        elif group:
            paired += 1
        else:
            singles += 1
        issued += run.bit_count()
        lane_words += demand
        loads += len(reads)
    return {
        "operand_bytes": 4 * lane_words * warps,
        "uniform_load_sites": loads * warps,
        "prefix_pc_visits": issued * warps,
        "empty": empty,
        "paired": paired,
        "single": singles,
        "decisions": {str(k): v for k, v in sorted(counts.items())},
    }


def price(programs, counts):
    need(set(programs) == set(PINS), "missing reader")
    n = tiles.size(counts)
    table, codes = canonical(counts)
    plain = [(*t[:3], 0) for t in table]
    original_table = tiles.descriptors(counts)
    need(
        all(t[:3] == d for t, d in zip(plain, original_table, strict=True)),
        "modified table",
    )
    rows = {
        a: replay(a, program, table if "t" in a else plain, codes, n)
        for a, program in programs.items()
    }
    active = sum(c >= 0 for c in codes)
    unit = tiles.THREADS * tiles.GRID_Y * 4
    baseline = rows[BASE]["operand_bytes"]
    need(
        baseline == unit * (2 * len(table) + active)
        and rows["tg"]["operand_bytes"] == baseline + unit * active,
        "descriptor charge",
    )
    for mode in "awt":
        reference = rows[mode + "g"]
        group = rows["c" + mode + "g"]
        inspect = rows["c" + mode + "p"]
        for field in ("operand_bytes", "uniform_load_sites", "decisions"):
            need(reference[field] == group[field] == inspect[field], "unmatched probe")
        need(
            reference["paired"] == group["paired"] and inspect["paired"] == 0,
            "wrong control",
        )
    model = probe.analyze(counts)
    origin = model["arms"]["no_probe"] - 16 * tiles.THREADS * model["calls"] + baseline
    for a, r in rows.items():
        saved = model["operand_saving"] if a.endswith("g") else 0
        r["saved"] = saved + baseline - r["operand_bytes"]
        r["instruction_delta"] = r["prefix_pc_visits"] - rows[BASE]["prefix_pc_visits"]
    return {
        "histogram": sha(encode(list(counts))),
        "n": n,
        "base": origin,
        "rows": rows,
    }
