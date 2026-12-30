"""Negative controls on the completed isolated receipts, never on a service."""

import json
from copy import deepcopy
from functools import partial

from ironmule._experience_store import encode, sha

from . import dream_fragments476_study as logic
from .dream_match import need

audit = logic.audit
study = logic.study
tr = study.tr
routes = study.routes


def faults(raw):
    caught = {}

    def reject(k, fn):
        need(k not in caught, "duplicate experiment")
        try:
            fn()
        except ValueError as exc:
            caught[k] = str(exc)
            return
        raise ValueError(f"unverified control {k}")

    start = json.loads(audit.proof.text(raw["attest474.z"], 2 << 20))
    recovery = study.continuation
    recovery.preceding(start)
    breaks = {
        "omitted_rejection": lambda doc: doc["steps"].pop(9),
        "late_orphan": lambda doc: doc["pending"].update(
            start=doc["pending"]["start"] + 1
        ),
        "lost_dead_worker": lambda doc: doc["pending"].update(code=sha(b"")),
        "changed_diagnostic": lambda doc: doc["steps"][16].update(
            diagnostic="rejected"
        ),
        "prefix_reordered": lambda doc: doc["steps"].reverse(),
        "wrong_sandbox": lambda doc: doc["monitors"].update(
            negoutput=doc["monitors"]["negwindow"]
        ),
        "numerical_fault_hidden": lambda doc: doc["steps"][10].update(mismatches=0),
    }
    for k, change in breaks.items():
        doc = deepcopy(start)
        change(doc)
        reject(k, partial(recovery.preceding, doc))
    current = audit.docs(raw)

    def compiler(r, record):
        ledger = audit.pre.controls.Ledger(
            {k + ".monitor": v.encode("ascii") for k, v in record["monitors"].items()}
        )
        return audit.compiler(r, record, ledger, record["freeze"]["t"])

    compiler(raw, current)
    recipe = study.get(raw, "begin419b")
    args = recipe["args"]
    for k, a in [
        ("entrypoint_missing", args[:3]),
        ("object_as_program", [*args[:3], args[2]]),
        ("injected_command", args + [args[2]]),
        ("switch", args[::-1]),
    ]:
        doc = {**raw, "begin419b.json": encode({**recipe, "args": a}) + b"\n"}
        reject(k, partial(compiler, doc, current))
    doc = deepcopy(current)
    doc["compile"][1]["worker"]["argv"] = sha(encode(args[3]))
    reject("wrong_compiler", partial(compiler, raw, doc))
    doc = deepcopy(current)
    doc["compile"][2]["start"] = doc["compile"][1]["start"]
    reject("compiler_overlap", partial(compiler, raw, doc))
    genes = current["freeze"]["design"]
    data = routes.unpack(raw["routes475.z"], current["steps"])
    tested = {}
    for k in genes["measure"]:
        p, body, _ = tr.bundle(raw, k)
        (item,) = [
            rec
            for rec in current["steps"]
            if rec["arm"] == k and rec["mode"] == "stress"
        ]
        witness = data[item["routes"]]
        shape = logic.symbolic.data.Sequence(body, p, tr.gen.path(k))
        terms = shape.operands()
        shape.cross_check(terms, witness)
        size = routes.ROW.size
        records = list(routes.vectors(witness))
        group = next(i for i, row in enumerate(records) if row[1] == 2)
        need(len(records) == 8 * group and group > 0, "incorrect path length")
        before = len(caught)
        for op, channels in (
            ("Shuffle", (2, 257)),
            ("Matrix", (2, 129, 257)),
            ("panel", (2, 257)),
        ):
            i = next(
                n
                for n, rec in enumerate(records[:group])
                if p.entries[rec[0]]
                in (("Scalar", "Shared4") if op == "panel" else (op,))
            )
            for channel in channels:
                at = i if channel == 2 else i + 7 * group
                mutant = bytearray(witness)
                mutant[routes.SIZE.size + at * size + channel * 2] ^= (
                    1 if op == "Shuffle" else 4
                )
                reject(
                    f"{k}_{op}_{channel}",
                    partial(shape.cross_check, terms, bytes(mutant)),
                )
        for j, offset in (("position", 0), ("epoch", 2)):
            mutant = bytearray(witness)
            mutant[routes.SIZE.size + size * group + offset] ^= 1
            reject(k + "_" + j, partial(routes.check, bytes(mutant), p, k, 0))
        report = study.unpack(item["trace"], p)
        stats = study.expected(genes, k, 4, "stress")[2]
        tr.activity(report, k, p, stats)
        for site in ("Wait", "Dot", "Store"):
            at = next(i for i, t in enumerate(p.entries) if t == site)
            mutant = bytearray(report)
            mutant[tr.ptx.REPORT.size + 4 + tr.contract.TRACE.size * at + 4] ^= 1
            reject(k + "_" + site, partial(tr.activity, bytes(mutant), k, p, stats))
        reject(
            k + "_missing_worker",
            partial(
                audit.original.inspection,
                {**item, "worker": {**item["worker"], "stdout": sha(b"")}},
                k,
                p,
                4,
                "stress",
                genes,
                witness,
            ),
        )
        tested[k] = len(caught) - before
        need(tested[k] == 13, "incomplete physical controls")
    need(len(tested) == 13 and len(caught) == 182, "unverified coverage")
    return {
        "rejected": caught,
        "per_body": tested,
        "verified": len(caught),
        "origin": sha(raw["attest474.z"]),
        "machine": sha(raw["attest475.z"]),
        "positive": True,
        "executed": False,
        "service": False,
    }
