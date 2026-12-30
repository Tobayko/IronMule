"""Control inspection for the launch-specialization experiment."""

import re
from collections import Counter

from ironmule import expert_swiglu_path as activation
from ironmule._experience_store import encode, sha

from . import dream_stripes658_limit as flow
from . import dream_uniform669_cuda as source
from .dream_match import need
from .dream_pairs494_counters import same

CONTROL = "2a7e0976029c770534cd4005e78cb441f0b2b121702d7ef7dea57d3336cf3777"
OPERAND = "c[0x0][0x194]"
LIMIT = "c[0x0][0x198]"
COEFFICIENT = "-1.4426950216293334961"
SITES = {
    "pair": (864, 868, 874, 875, 876),
    "single": (1854, 1857, 1865, 1866, 1867),
    "fold": (2684, 2685, 2686, 2687, 2688, 2689, 2690, 2697),
}
DEST = {"pair": (991, 913), "single": (1978, 1902), "fold": (2708, 2698, 2724, 2735)}


def baseline(rows):
    """Trace the old uniform decision, independently of register identifiers."""
    need(type(rows) is list and len(rows) == 2760, "unverified device size")
    found = {}
    for mode, sites in SITES.items():
        name, code, fields = rows[sites[0]]
        need(
            not name and code == "IMAD.MOV.U32" and fields[1:] == ["RZ", "RZ", OPERAND],
            "uniform value",
        )
        register = fields[0]
        seq = (
            (("GT", 2, False), ("NE", 1, True), ("NE", 2, False))
            if mode == "fold"
            else (("NE", 1, True), ("NE", 2, False))
        )
        for index, (condition, constant, invert) in enumerate(seq):
            i, j = sites[1 + 2 * index : 3 + 2 * index]
            guard, ins, args = rows[i]
            p = args[0]
            need(
                not guard
                and re.fullmatch("P[0-6]", p)
                and ins == "ISETP." + condition + ".AND"
                and args[1:] == ["PT", register, hex(constant), "PT"]
                and rows[j]
                == (
                    "@" + ("!" if invert else "") + p,
                    "BRA",
                    [hex(16 * DEST[mode][index])],
                ),
                "different activation branch",
            )
            for pc in range(sites[0] + 1, j):
                _, op, v = rows[pc]
                need(op != "BRA" or pc in sites, "ambiguous switch")
                need(op == "BRA" or v[0] != register, "overwritten equality")
                if pc > i:
                    need(v[0] != p, "overwritten comparison")
            take = (
                source.PROP.value > constant
                if condition == "GT"
                else source.PROP.value != constant
            )
            need(take == invert, "different uniform execution")
        if mode == "fold":
            need(
                rows[sites[-1]] == ("", "BRA", [hex(16 * DEST[mode][-1])]),
                "different join",
            )
        found[mode] = {
            "sites": list(sites),
            "branches": list(DEST[mode]),
            "issued": len(sites),
        }
    need(sha(encode(rows)) == CONTROL, "foreign baseline")
    return found


def reads(block):
    """Identify both direct and wide accesses to the two scalar parameters."""
    result = Counter()
    for _, op, fields in block:
        for term in fields:
            if "c[" not in term:
                continue
            constant = re.fullmatch(r"-?c\[0x0\]\[(0x[0-9a-f]+)\]", term)
            need(constant is not None, "unknown constant")
            offset = int(constant.group(1), 16)
            size = 8 if op.endswith(".64") else 4
            for key, at in (("op", 404), ("limit", 408)):
                if offset < at + 4 and offset + size > at:
                    result[key] += 1
    return result


def specialized(block, n):
    """Check instruction inventory and lexical order. This is not a value proof."""
    need(
        type(n) is int and n in (1, 2) and not reads(block), "specialized argument load"
    )
    hist = Counter(op for _, op, _ in block)
    allowed = ("FMUL.FTZ", "MUFU.EX2", "FADD.FTZ", "MUFU.RCP", "STG.E")
    amounts = (3, 1, 1, 1, 1)
    need(
        all(hist[op] == n * q for op, q in zip(allowed, amounts, strict=True))
        and not any(op.startswith(("FMNMX", "MUFU.TANH", "FFMA", "BRX")) for op in hist)
        and sum(op == "FMUL.FTZ" and args[-1] == COEFFICIENT for _, op, args in block)
        == n
        and sum(op == "FADD.FTZ" and args[-1] == "1" for _, op, args in block) == n,
        "different activation",
    )
    opened = Counter()
    entries = []
    for i, (guard, op, args) in enumerate(block):
        if op not in allowed:
            continue
        need(
            not guard
            and len(args) == (2 if op in ("MUFU.EX2", "MUFU.RCP", "STG.E") else 3),
            "guarded sequence",
        )
        if op == "FMUL.FTZ":
            if args[-1] == COEFFICIENT:
                step = 0
            elif opened[3] > opened[4]:
                step = 4
            else:
                step = 5
        else:
            step = {"MUFU.EX2": 1, "FADD.FTZ": 2, "MUFU.RCP": 3, "STG.E": 6}[op]
        need(not step or opened[step - 1] > opened[step], "reordered arithmetic")
        opened[step] += 1
        entries.append(i)
    need(all(opened[k] == n for k in range(7)), "incomplete arithmetic")
    return entries


def inventory(rows, loops, shape, a):
    need(type(a) is source.Variant, "different arm")
    start = (41, shape["other"], shape["fold"])
    end = (shape["other"], shape["fold"], shape["end"])
    schedule = {}
    need(not reads(rows[:41] + rows[shape["end"] :]), "unguarded read")
    for mode, expr, i, j in zip(flow.MODES, a.assignments, start, end, strict=True):
        t = loops[mode]["end"] + 1
        n = 1 if mode == "fold" else 2
        need(i < t < j and not reads(rows[i:t]), "activation before reduction")
        report = reads(rows[t:j])
        if expr == source.OP:
            sites = [t + k for k in specialized(rows[t:j], n)]
            sinks = activation.trace(rows[t:j], n)
            edges = activation.producers(rows[loops[mode]["start"] : t], sinks)
            need(
                sorted(t + v for s in sinks for v in s.chain) == sites,
                "incomplete arithmetic proof",
            )
        else:
            need(report == Counter(op=1, limit=3 * n), "missing control")
            sites = []
            sinks = edges = ()
        schedule[mode] = {
            "sites": sites,
            "chains": [
                {
                    "gate": s.gate,
                    "up": s.up,
                    "chain": list(s.chain),
                    "sources": list(pair),
                }
                for s, pair in zip(sinks, edges, strict=True)
            ],
            "parameters": dict(report),
            "begin": t,
            "end": j,
        }
    return schedule


def assess(control, stream, study, observed, population, order):
    need(sha(encode(stream["0"])) == CONTROL, "different calibration")
    same(control, flow.measure(stream["0"], study["0"]["inherited"])["costs"])
    scores, selected = flow.score(study, stream, control, population, order)
    panel = {}
    for a in source.arms():
        k = a.key
        costs = scores[k]
        rows = stream[k]
        rejected = list(costs["reasons"])
        if k == "0":
            rejected.append("control")
        if costs["bytes"] * 100 > 44160 * 95:
            rejected.append("text_margin")
        schedule = {}
        if rows[:9] != stream["0"][:9]:
            rejected.append("empty")
        shape = costs["shape"]
        if shape is not None:
            other, cut = shape["other"], shape["fork"]
            if (
                cut - other != 11
                or rows[cut][:2] != ("@!P1", "BRA")
                or rows[cut][2][0] != "P2"
            ):
                rejected.append("fork")
            if (
                rows[other:cut].count(
                    ("", "ISETP.GE.U32.AND", ["P1", "PT", "R2", "0x4", "PT"])
                )
                != 1
            ):
                rejected.append("guard")
            try:
                schedule = inventory(rows, study[k]["inherited"], shape, a)
            except ValueError:
                rejected.append("unverified_tail")
        else:
            rejected.append("structure")
        if not rejected:
            need(
                k in selected
                and schedule
                and costs["probe_only"]
                and study[k]["preflight"],
                "undocumented admission",
            )
        panel[k] = {
            "bounds": costs,
            "refusals": sorted(set(rejected)),
            "tails": schedule,
            "consider": not rejected,
        }
    need(
        panel["0"]["refusals"] == ["control", "text_margin"] and panel["0"]["tails"],
        "control veto",
    )
    changed = []
    for i, name in enumerate(flow.MODES):
        for j in range(8):
            if j & (1 << i):
                continue
            u, v = str(j), str(j + (1 << i))
            old, new = scores[u], scores[v]
            changed.append(
                {
                    "axis": name,
                    "prior": u,
                    "after": v,
                    "bytes": new["bytes"] - old["bytes"],
                    "registers": new["registers"] - old["registers"],
                    "aliases": old["code"] == new["code"],
                }
            )
    pool = [k for k in selected if panel[k]["consider"]]
    forecast = {
        "shorter": sum(item["bytes"] < 44160 for item in scores.values()),
        "triple": 44160 - scores["7"]["bytes"],
        "loop_matches": sum(
            v["inherited"][m]["sites"] == flow.LIMITS[m][0]
            for v in study.values()
            for m in flow.MODES
        ),
        "first": bool(pool) and pool[0] == "7",
        "combined": "7" in pool,
    }
    return dict(
        results=panel,
        pool=pool,
        differences=changed,
        forecast=forecast,
        prior=sha(encode(observed)),
        **flow.STATUS,
    )
