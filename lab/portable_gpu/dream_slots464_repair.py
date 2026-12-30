"""Bind the failed calibration and the bounded extension of the CPU verifier.

The original 107 inputs and their order remain unchanged. The first
record is only valid on the first reader. All later ones require the
corrected reader. A failed initialization is never a successful sample.
"""

from collections import Counter
from itertools import product
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_slots464_design as study
from .dream_match import need

tr, proof, same = study.tr, study.proof, study.same
PINS = {
    "reload464.md": "725421a183a79f442a1baef8602792b56014daed9fdbc21cfe926a3a0a984ce5",
    "numeric464.py": "c0640ceb22f9cf6c8478705b3d8c0101abb3a0a5147b67e735bccd96ddb1d879",
    "first_checks464.py": "2d8a187bb2820225306da116da81d73da6249bb50ff26a01819a427b64f1136b",
    "preserve464.py": "776e58d2d1de98590ce37cba710efde8d8908d8fa9760cf26b737d1c81f54b54",
    "halt464.json": "3e08a82b48b96df9c6f2f879f8a9fb81544513157a086e9302a9d9fac57bffc4",
}
PREVIOUS = "bafb63d62c9eb32d3bd4ffc7ff5f272bb4992ce548dfe2064a1c4a59735d7495"
PATCH = "case 0x3c:return a^b;"


def sources():
    old = tr.body.sources()
    need(sha(old["main.cpp"]) == PREVIOUS, "unknown reader")
    text = old["main.cpp"].decode("ascii")
    anchor = 'default:reject("unknown-logic");'
    text = tr.body.once(text, anchor, PATCH + "\n            " + anchor)
    return {**old, "main.cpp": text.encode("ascii")}


def truth_tables():
    gates = {
        0xC0: lambda a, b, c: a & b,
        0xFC: lambda a, b, c: a | b,
        0xF8: lambda a, b, c: a | (b & c),
        0x78: lambda a, b, c: a ^ (b & c),
        0x3C: lambda a, b, c: a ^ b,
    }
    for table, fn in gates.items():
        for a, b, c in product(range(2), repeat=3):
            need(
                fn(a, b, c) == (table >> (4 * a + 2 * b + c)) & 1, "invalid logic table"
            )
    return set(gates)


def value(word, program):
    if word == "RZ":
        return 328
    if word.startswith("0x"):
        return 512 + program.constants.index(int(word, 16))
    if word.startswith("R") and word[1:].isdigit():
        return int(word[1:])
    raise ValueError("unexpected logic operand")


def logic(raw, programs):
    """Independently match every logic instruction to its encoded row."""
    tables = truth_tables()
    counts = Counter()
    changed = []
    for arm, p in programs.items():
        image = study.get(raw, "asm-" + arm)["image"]
        text = proof.text(raw["sass-" + arm + ".z"], 512 << 10)
        lines = proof.listing.parse(text, image, arm)
        need(len(lines) == len(p.entries), "instruction count")
        for i, (pred, op, terms) in enumerate(lines):
            is_logic = op == "LOP3.LUT"
            need(is_logic == (p.entries[i] in ("Lop", "LopPred")), "missing lookup")
            if not is_logic:
                continue
            table = int(terms[-2], 16)
            need(table in tables and terms[-1] == "!PT", "unsupported lookup")
            dest = terms[0]
            is_pred = dest.startswith("P")
            pred_args = ["RZ"] if is_pred else []
            same(terms[1:-5], pred_args)
            kind = "LopPred" if is_pred else "Lop"
            out = 320 + int(dest[1:]) if is_pred else value(dest, p)
            cond = {"": 327, "@P0": 320, "@P2": 322, "@!P0": 4416, "@!P2": 4418}[pred]
            xyz = [value(x, p) for x in terms[-5:-2]]
            same(
                list(p.row(i)),
                [tr.si.OPS.index(kind), cond, 4, 0, out, *xyz, *([0] * 8), table, 0],
            )
            counts[table] += 1
            if table == 0x3C:
                need(
                    arm.startswith("x")
                    and not pred
                    and not is_pred
                    and terms[2] == hex(5184 if arm[-2] == "p" else 4672)
                    and terms[3] == "RZ",
                    "unexpected cursor",
                )
                changed.append([arm, i, terms])
    need(
        counts == {192: 1360, 248: 48, 252: 48, 120: 40, 60: 6}
        and ["xj8p2", 201, ["R12", "R12", "0x1440", "RZ", "0x3c", "!PT"]] in changed,
        "unexpected instruction coverage",
    )
    return {
        "logic_count": sum(counts.values()),
        "truth_assignments": 8 * len(tables),
        "sites": changed,
    }


def receipt(obj):
    return sha(encode(obj) + b"\n")


def plan(raw, programs, first):
    for k, v in PINS.items():
        need(sha(raw[k]) == v, "changed interruption evidence")
    old = study.get(raw, "halt464")
    marker = old["stop"]
    files = old["files"]
    need(
        receipt(first) == files["freeze.json"]
        and receipt(marker) == files["use-arithxj8p2.json"]
        and old["observed"] == 1
        and old["success"] is False
        and sha(old["monitor"].encode()) == files["arithxj8p2.monitor"]
        and sha(old["stderr"].encode()) == files["arithxj8p2.stderr"]
        and old["stderr"]
        == "rejected unknown-logic sample=0 cta=0 pc=201 t=0 line=202\n"
        and old["monitor"].endswith('{ "exit-code": 93 }\n')
        and proof.index(marker["start"]),
        "missing rejection evidence",
    )
    same(first["design"]["order"][:2], ["arithpj8p0", "arithxj8p2"])
    same(
        marker,
        {
            "arm": "xj8p2",
            "index": 0,
            "code": sha(programs["xj8p2"].code),
            "freeze": sha(encode(first)),
            "binary": marker["binary"],
            "start": marker["start"],
            "tag": "arithxj8p2",
            "mode": "marker",
        },
    )
    return {
        "original": PINS,
        "change": PATCH,
        "freeze": marker["freeze"],
        "halted": marker["start"],
        "launch": sha(raw["resume464.py"]),
        "reader": sha(Path(__file__).read_bytes()),
        "verification": sha(
            Path(__file__).with_name("dream_slots464_checks.py").read_bytes()
        ),
        "source": {k: sha(v) for k, v in sources().items()},
        "logic": logic(raw, programs),
        "completed": 1,
        "suffix": first["design"]["order"][1:],
        "vectors": first["design"]["spec"]["markers"],
    }


def check(raw, docs, ledger, last, programs):
    resume = docs["resume"]
    meta = resume["freeze"]
    first = docs["steps"][0]
    old = study.get(raw, "halt464")
    files = old["files"]
    failed = old["stop"]
    now = meta["t"]
    need(
        proof.index(now)
        and last < failed["start"] < now
        and failed["binary"] == docs["built"]["binary"]
        and receipt(first) == files["view-arithpj8p0.json"]
        and receipt(docs["built"]) == files["built.json"]
        and all(
            receipt(j) == files["compile" + str(i) + ".json"]
            for i, j in enumerate(docs["compile"])
        ),
        "missing completed prefix",
    )
    same(
        {k: docs["steps"][1][k] for k in ("arm", "code", "index", "tag", "mode")},
        {k: failed[k] for k in ("arm", "code", "index", "tag", "mode")},
    )
    same(
        meta,
        {
            "t": now,
            "design": docs["freeze"]["design"],
            "repair": plan(raw, programs, docs["freeze"]),
        },
    )
    build = resume["built"]
    steps = resume["compile"]
    args = study.get(raw, "begin419b")["args"]
    need(
        len(args) == len(steps) == 3
        and study.body_limits(proof.prior.prior._bound(raw["assembly464b.z"]))
        == build["asm"]
        and proof.digest(build["object"])
        and proof.digest(build["binary"])
        and all(build[k] != docs["built"][k] for k in ("object", "binary", "asm"))
        and build["source"] == sha(encode(meta)),
        "wrong verifier repair",
    )
    for i, (job, argv) in enumerate(zip(steps, args, strict=True)):
        elapsed = ledger.accept(job["worker"], "checkb464cc" + str(i), argv)
        now = study.interval(job, now, elapsed)
    need(proof.index(build["end"]) and build["end"] > now, "uncommitted repair")
    return build["source"], build["binary"], build["end"]
