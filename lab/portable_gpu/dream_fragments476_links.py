"""Bind identical preactivation streams to independent PTX and SASS receipts.

A local replay with the exact reference supplies the bytes. The export
contains only a map of digests, the differences in coverage, and the number
of partial inputs reconstructed after a cold restart. No device claim.
"""

import json

from ironmule._experience_store import encode, sha

from . import dream_fragments475_bound as audit
from .dream_match import need

study, gen, tr = audit.study, audit.gen, audit.tr
get = study.get


def checkout(raw, *, reference=None):
    front = json.loads(audit.proof.text(raw["attest474.z"], 2 << 20))
    back = audit.docs(raw)
    plan = front["freeze"]["design"]["reference"]
    need(plan == back["freeze"]["design"]["spec"], "distinct references")
    boundary = plan["main"]
    if reference is not None:
        need(
            type(reference) is bytes
            and sha(reference) == boundary["fused"]
            and len(reference) == 835584 * 4,
            "different oracle",
        )
    first = get(raw, "result474")["programs"]
    second = get(raw, "result475")["programs"]

    def index(rows, count):
        records = [item for item in rows if item["mode"] is None]
        answer = {(v["arm"], v["index"]): v for v in records}
        need(len(records) == len(answer) == count, "ambiguous measurements")
        return answer

    ptx = index(front["steps"], 64)
    sass = index(back["steps"], 52)
    routes = study.routes.unpack(raw["routes475.z"], back["steps"])
    _, (original, _, _) = study.parents(raw)
    pairs = []
    p_checked = set()
    s_checked = set()
    for k in gen.ARMS:
        a, b = first[k]["owner"], second[k]["owner"]
        p, _, _ = tr.bundle(raw, k)
        offset = 0
        for i, (lo, hi, pin) in enumerate(boundary["parts"]):
            before = ptx[a, i]
            p_checked.add((a, i))
            trailer = bytes.fromhex(before["trailer"])
            full = before["worker"]["stdout"]
            need(
                offset == lo < hi
                and before["actual"] == pin
                and not before["mismatches"]
                and before["size"] == hi - lo + len(trailer),
                "invalid intermediate stream",
            )
            if b in gen.PARENTS:
                item = get(original, f"step-m{b}a{i}")
                tail = tr.contract.inflate(
                    original[f"trace-m{b}a{i}.z"], tr.contract.extent(p)
                )
                packet = b""
                out = item["step"]["stdout"]
                need(
                    item["oracle"] == item["observed"] == pin
                    and item["tail"] == sha(tail)
                    and item["bytes"] == hi - lo + len(tail),
                    "changed inherited stream",
                )
            else:
                item = sass[b, i]
                s_checked.add((b, i))
                tail = study.unpack(item["trace"], p)
                packet = routes[item["routes"]]
                out = item["worker"]["stdout"]
                need(
                    item["expected"] == item["actual"] == pin
                    and item["mismatches"] == 0
                    and sha(tail) == item["batch"]
                    and item["size"] == hi - lo + len(tail) + len(packet),
                    "changed machine stream",
                )
            if reference is not None:
                source = reference[lo:hi]
                need(
                    sha(source) == pin
                    and sha(source + trailer) == full
                    and sha(source + tail + packet) == out,
                    "response does not match oracle",
                )
            pairs.append(
                [
                    k,
                    i,
                    lo,
                    hi,
                    pin,
                    a,
                    b,
                    sha(trailer),
                    sha(tail),
                    sha(packet),
                    full,
                    out,
                ]
            )
            offset = hi
        need(offset == 835584 * 4, "incomplete partition")
    need(
        set(ptx) == p_checked and set(sass) == s_checked and len(pairs) == 80,
        "unaccounted execution",
    )
    return {
        "pairs": pairs,
        "binding": sha(encode(pairs)),
        "reference": boundary["fused"],
        "values_per_name": 835584,
        "distinct_ptx": len(ptx) // 4,
        "distinct_sass_new": len(sass) // 4,
        "distinct_machine_bodies": len(
            {v["owner"] for k, v in second.items() if k in gen.ARMS}
        ),
        "reconstructed_ptx_parts": sum(v["mode"] is None for v in front["steps"][:62]),
        "device": False,
        "adopt": False,
        "text_quality": None,
        "independent_replications": 0,
    }
