"""Verify numerical partitions and targeted mutations of the J16 intermediate program."""

import json
from pathlib import Path

from ironmule import program_aliases as aliases
from ironmule._experience_store import encode, sha

from . import dream_fragments474_ptx as trans
from . import dream_pipeline445_audit as controls
from .dream_match import need

proof = trans.receipts
gen = trans.gen
same = proof.same
get = proof.get
ir = trans.ir
result = trans.analysis
SAMPLES = ("dj16p0", "bj16x0", "wj16p4", "vj16x4")
PROTOCOL = "bf41d82377852c64dc8251c584a11215d00e2dc29f0ff25423a4b00d0dbacbfb"
EXE = "/bin198/host"
IDENTITY = "17fb1a8f50c1b74551294447cc8b4a7b460b6dba71373ac14a98c83206d0b1c2"


def reference(raw):
    need(
        sha(raw["check445.z"]) == proof.build.previous.root.PINS["check445.z"],
        "unverified interpreter",
    )
    data = controls.expand(raw)
    spec = get(data, "launch")
    calibration = get(data, "markers")
    body = get(data, "built")
    need(
        sha(data["launch.json"]) == controls.PIN
        and spec["binary"] == body["binary"]
        and body["body"]
        == sha(Path(ir.__file__).with_name("dream_pipeline445.cpp").read_bytes())
        and body["parser"] == sha(Path(ir.__file__).read_bytes())
        and body["guard"] == sha(raw["direct251.py"])
        and not spec["device_run"]
        and spec["vectors"] == get(raw, "expected414")["vectors"],
        "unmatched simulator",
    )
    main = spec["oracle"]["16"]
    need(
        len(main["columns"]) == 96
        and sum(main["columns"]) == 816
        and len(main["parts"]) == 4,
        "different counts",
    )
    for i, (start, end, pin) in enumerate(main["parts"]):
        need(
            proof.digest(pin) and (start, end) == result.partition(main["columns"], i),
            "different reference ranges",
        )
    return {
        "main": main,
        "vectors": spec["vectors"],
        "binary": spec["binary"],
        "arithmetic": calibration["expected"]["16"],
        "markers": calibration["vectors"],
        "columns": [(7 - 3 * x) % 16 + 1 for x in range(96)],
    }


def inspect_entry(raw, arm):
    entry = proof.unpack(raw["entry-" + arm + ".z"])
    p = trans.program(raw, arm)
    trial = b"ret;"
    bound = b".minnctapersm " + (b"2" if gen.flags(arm)[0] else b"1")
    bad = {
        "other_symbol": entry.replace(gen.symbol(arm)[6:].encode(), b"other", 1),
        "declaration": entry.replace(b".param .u64", b".param .f32", 1),
        "extra_loop": entry.replace(
            trial, b'.pragma "nounroll";\n.pragma "nounroll";\n' + trial, 1
        ),
        "extra_scope": entry[:-1],
        "wrong_bound": entry.replace(bound, b".minnctapersm 3", 1),
        "unknown": entry.replace(trial, b"x.unknown;", 1),
    }
    need(
        len(set(bad.values())) == 6 and entry not in bad.values(), "duplicate challenge"
    )
    for mutation in bad.values():
        try:
            trans.translate(mutation, arm)
        except ValueError:
            continue
        raise ValueError("unrecognized boundary alteration")
    return p, {"entry": sha(entry), "code": p.metadata(), "boundary_tests": sorted(bad)}


def faults(programs):
    values = list(result.perturb(programs[SAMPLES[0]]))
    need(tuple(x[0] for x in values) == controls.FAULTS, "changed marker design")
    variants = {name: (SAMPLES[0], spec, data) for name, spec, data in values}
    # Delete the last conditional guard over a future copy. Its fallthrough
    # will issue after the eighth reduction, which is an invalid ninth tile.
    arm = SAMPLES[-1]
    p = programs[arm]
    base = ir.HEADER.size + 8 * len(p.values)

    def row(i):
        return list(ir.INST.unpack_from(p.code, base + i * ir.INST.size))

    choices = [
        i
        for i, op in enumerate(p.ops)
        if op == "Cond"
        and i < row(i)[-1]
        and "Commit" in p.ops[i : row(i)[-1]]
        and "Fill" in p.ops[i : row(i)[-1]]
    ]
    need(choices, "missing drain condition")
    pos = choices[-1]
    record = row(pos)
    record[-1] = pos + 1
    at = base + pos * ir.INST.size
    code = p.code[:at] + ir.INST.pack(*record) + p.code[at + ir.INST.size :]
    need(code != p.code, "unchanged branch")
    variants["drain"] = (arm, {"pc": pos, "reason": "drain", "sha256": sha(code)}, code)
    # Remove the inner return to work on the second pair of fragments.
    # This leaves half of the first shared slab unread at the next wait.
    inside = [
        i
        for i, name in enumerate(p.ops)
        if name in ("Jump", "Cond")
        and row(i)[-1] < i
        and "Matrix" in p.ops[row(i)[-1] : i]
        and "Wait" not in p.ops[row(i)[-1] : i]
    ]
    need(len(inside) == 1, "missing window edge")
    at = inside[0]
    record = row(at)
    record[-1] = at + 1
    pos = base + at * ir.INST.size
    code = p.code[:pos] + ir.INST.pack(*record) + p.code[pos + ir.INST.size :]
    need(code != p.code, "unchanged branch")
    variants["window"] = (
        arm,
        {"pc": at, "reason": "incomplete-stage", "sha256": sha(code)},
        code,
    )
    return variants


def owners(programs):
    need(tuple(programs) == gen.ARMS, "not every named program accounted for")
    rows = tuple(
        aliases.Program(k, v.code, encode([gen.ancestor(k), v.metadata(), list(v.ops)]))
        for k, v in programs.items()
    )
    reused = aliases.representatives(rows)
    for k, i in reused.items():
        need(programs[i] == programs[k], "unmatched translated data")
    need(len({reused[k] for k in SAMPLES}) == len(SAMPLES), "duplicate controls")
    return reused


def plan(raw):
    need(
        sha(raw["protocol474.md"]) == PROTOCOL
        and sha(raw["identity476.md"]) == IDENTITY
        and get(raw, "attest473")["specialized"] == 80
        and not get(raw, "attest473")["gpu"],
        "different protocol",
    )
    ref = reference(raw)
    programs = {}
    entries = {}
    for k in gen.ARMS:
        programs[k], entries[k] = inspect_entry(raw, k)
    reps = owners(programs)
    roots = {
        k: ir.translate(proof.unpack(raw["entry-" + k + ".z"]), k) for k in gen.PARENTS
    }
    need(
        not {p.code for p in programs.values()}.intersection(
            p.code for p in roots.values()
        ),
        "parent replay requires previous receipts",
    )
    negatives = faults(programs)
    desc = {
        "arms": list(gen.ARMS),
        "programs": entries,
        "representatives": reps,
        "alias_protocol": IDENTITY,
        "reuse_reader": sha(Path(aliases.__file__).read_bytes()),
        "reference": ref,
        "controls": list(SAMPLES),
        "protocol": PROTOCOL,
        "rejected_variants": {k: v[:2] for k, v in negatives.items()},
        "probes": list(negatives),
        "parts": 4,
        "device": False,
        "service": False,
        "supervisor": sha(raw["direct251.py"]),
        "front_end": sha(Path(trans.__file__).read_bytes()),
        "reader": sha(Path(__file__).read_bytes()),
        "runner": sha(raw["numeric474.py"]),
        "prior": sha(raw["attest473.json"]),
    }
    return programs, negatives, desc


def cases(programs, negatives):
    for k in SAMPLES:
        yield "mark" + k, k, 0, programs[k].code, ""
    for name, (k, spec, data) in negatives.items():
        yield "neg" + name, k, 0, data, name
    for k, owner in owners(programs).items():
        if k != owner:
            continue
        for i in range(4):
            yield "part" + k + str(i), k, i, programs[k].code, None


def stats(reply, p, arm, cols, index):
    need(type(reply) is bytes and len(reply) == result.REPORT.size, "bad trailer")
    *values, mask = result.REPORT.unpack(reply)
    stats = dict(zip(result.COUNTERS, values, strict=True))
    bits = int.from_bytes(mask, "little")
    report = trans.evaluate(stats, bits, arm, p, cols, index)
    return {"counters": stats, "activity": report, "mask": sha(mask)}


def observation(item, ref, p, arm, part, mode):
    if mode and mode not in ("rounding", "cross"):
        data = item["diagnostic"].encode("ascii")
        need(
            data.startswith(b"rejected ")
            and len(data) < 256
            and item["worker"]["stdout"] == sha(data)
            and item["size"] == len(data),
            "invalid rejection",
        )
        error = data.split()[1].decode()
        if mode == "drain":
            need(error == "issue", "unexplained drain failure")
        return {"error": error, "arithmetic": False}
    cols = ref["main"]["columns"] if mode is None else ref["columns"]
    a, b = result.partition(cols, part)
    wanted = ref["main"]["parts"][part][2] if mode is None else ref["arithmetic"]
    need(
        b - a + result.REPORT.size == item["size"] and proof.digest(item["actual"]),
        "partition extent",
    )
    info = stats(bytes.fromhex(item["trailer"]), p, arm, cols, part)
    if mode:
        need(
            item["actual"] != wanted
            and 0 < item["mismatches"] <= (b - a) // 4
            and 0 <= item["first"] < (b - a) // 4,
            "missing numerical mismatch",
        )
    else:
        need(
            item["actual"] == wanted
            and item["mismatches"] == 0
            and item["first"] is None,
            "wrong numerical stream",
        )
    return {
        "error": "fused stream mismatch" if mode else None,
        "arithmetic": True,
        "values": (b - a) // 4,
        **info,
    }


def replay(raw):
    docs = json.loads(proof.text(raw["attest474.z"], 2 << 20))
    need(type(docs) is dict, "invalid receipt table")
    programs, negative, desc = plan(raw)
    freeze = docs["freeze"]
    same(freeze["design"], desc)
    last = get(raw, "attest473")["last"]
    need(proof.index(freeze["t"]) and last < freeze["t"], "overlapping studies")
    ledger = controls.Ledger(
        {k + ".monitor": v.encode("ascii") for k, v in docs["monitors"].items()}
    )
    steps = docs["steps"]
    fixed = sha(encode(freeze))
    order = list(cases(programs, negative))
    reps = desc["representatives"]
    distinct = len(set(reps.values()))
    expected = 14 + 4 * distinct
    need(len(steps) == len(order) == expected, "missing check")
    markers = {}
    losses = {}
    observed = {k: [] for k in gen.ARMS}
    last = freeze["t"]
    for entry, (tag, arm, index, code, mode) in zip(steps, order, strict=True):
        args = [EXE, str(index)] + (["probe"] if mode else [])
        job = entry["worker"]
        same(
            [tag, arm, index, sha(code), mode, fixed],
            [entry[k] for k in ("tag", "arm", "index", "code", "mode", "freeze")],
        )
        need(
            proof.digest(job["stdout"])
            and type(entry["size"]) is int
            and entry["size"] > 0,
            "missing result",
        )
        duration = ledger.accept(job, tag, args, job["stdout"])
        need(
            last < entry["start"]
            and proof.index(entry["end"])
            and entry["start"] + duration <= entry["end"],
            "clock overlap",
        )
        last = entry["end"]
        verdict = observation(entry, desc["reference"], programs[arm], arm, index, mode)
        if mode is None:
            observed[arm].append(verdict)
        elif mode:
            if mode != "drain":
                same(verdict["error"], negative[mode][1]["reason"])
            if mode in ("cross", "rounding"):
                same(verdict["counters"], markers[arm]["counters"])
                same(verdict["mask"], markers[arm]["mask"])
            losses[mode] = verdict
        else:
            markers[arm] = verdict
    need(
        len(ledger.elapsed) == len(ledger.workers) == expected
        and set(ledger.monitors) == set(ledger.elapsed)
        and len(losses) == 10
        and len(markers) == 4,
        "duplicate or missing record",
    )
    items = {}
    for arm, owner in reps.items():
        need(arm == owner or not observed[arm], "repeated alias")
        values = observed[owner]
        total = sum(v["values"] for v in values)
        need(len(values) == 4 and total == 835584, "challenge coverage")
        items[arm] = {
            "values": total,
            "parts": len(values),
            "owner": owner,
            "instructions": len(programs[arm].ops),
            "registers": programs[arm].registers,
            "counters": {
                k: sum(v["counters"][k] for v in values) for k in result.COUNTERS
            },
            "masks": [v["mask"] for v in values],
            "activity": [v["activity"]["visited"] for v in values],
        }
    return {
        "programs": items,
        "negative": losses,
        "markers": len(markers),
        "workers": len(ledger.workers),
        "elapsed": sum(ledger.elapsed.values()),
        "last": last,
        "distinct": distinct,
        "parts": 4 * distinct,
        "values": sum(items[k]["values"] for k in set(reps.values())),
        "including_reuse": sum(v["values"] for v in items.values()),
        "syntax_faults": 6 * len(items),
        "device": False,
        "adopt": False,
        "g2": False,
        "activation_checked": False,
    }
