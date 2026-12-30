"""Bind recorded CPU pairs to both numerical replies without exporting model data."""

import json

from ironmule._experience_store import encode, sha

from . import dream_slots466_learn as report
from .dream_match import need

gen, audit = report.gen, report.audit
study = report.paired.review.study
PROTOCOL = "c93cf83d98cfcb4e27e1a44ad3c8d048aa398dd38330d4d6aaae7b2c12f456cd"


def replies(raw):
    front = json.loads(audit.text(raw["attest463.z"], 2 << 20))
    back = report.paired.review.numerical.docs(raw)
    a = {(x["arm"], x["index"]): x for x in front["steps"] if x["mode"] is None}
    b = {(x["arm"], x["index"]): x for x in back["steps"] if x["mode"] is None}
    need(
        tuple(a) == tuple(b) == tuple((k, i) for k in gen.ARMS for i in range(4)),
        "incomplete match",
    )
    return front["freeze"]["design"]["reference"]["main"], a, b


def commitments(raw):
    need(sha(raw["private466.md"]) == PROTOCOL, "unknown local obligations")
    jobs = audit.get(raw, "jobs461")
    full = study.tr.ptx.PINS[8]
    reference, front, back = replies(raw)
    pairs = []
    for arm in gen.ARMS:
        observed = jobs["answer460-" + arm + ".json"]
        need(
            observed["actual"] == observed["stage"]["stdout"] == full
            and observed["identical"]
            and observed["length"] == 443392 * 8,
            "changed CPU digest",
        )
        program = study.tr.machine(raw, arm)
        start = 0
        for i, (lo, hi, pin) in enumerate(reference["parts"]):
            a = front[arm, i]
            b = back[arm, i]
            ptx = bytes.fromhex(a["trailer"])
            asm = study.unpack(b["trace"], program)
            need(
                start == lo < hi
                and a["actual"] == b["actual"] == b["expected"] == pin
                and a["size"] == hi - lo + len(ptx)
                and b["size"] == hi - lo + len(asm)
                and sha(asm) == b["batch"]
                and not a["mismatches"]
                and not b["mismatches"],
                "unmatched projection",
            )
            pairs.append(
                [
                    arm,
                    i,
                    lo,
                    hi,
                    pin,
                    sha(ptx),
                    sha(asm),
                    a["worker"]["stdout"],
                    b["worker"]["stdout"],
                ]
            )
            start = hi
        need(start == 443392 * 4, "unmatched partitions")
    need(
        len(pairs) == 64 and len({row[0] for row in pairs}) == 16,
        "wrong numerical extent",
    )
    return {
        "protocol": PROTOCOL,
        "checker": sha(raw["private466.py"]),
        "pairs": pairs,
        "bytes": sum(row[3] - row[2] for row in pairs),
        "linked": sha(encode(pairs)),
        "oracle": full,
        "fused": reference["fused"],
        "credential": False,
        "device_execution": False,
        "activation_checked": False,
        "replicates": 0,
        "portable_model_outputs": False,
        "g2": False,
    }
