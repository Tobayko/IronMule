"""Adversarial replay on copies of the interrupted physical-reader transcript."""

from copy import deepcopy
from functools import partial

from ironmule._experience_store import encode, sha

from . import dream_slots464_seal as log
from .dream_match import need

veto = log.veto
study = log.study


def credit(raw, docs, programs, probes, spec):
    return log.credit(raw, docs, programs, probes, spec)[1]


def ablations(raw):
    """Exercise internal links even if an attacker recomputes outer digests."""
    archive = log.docs(raw)
    programs, probes, spec = study.plan(raw)
    tested = {}

    def reject(tag, f):
        need(tag not in tested, "duplicate fault")
        try:
            f()
        except ValueError as exc:
            tested[tag] = str(exc)
            return
        raise ValueError("missed integrity check " + tag)

    # Keep one positive control. A reader broken on every input cannot pass.
    last, _, _, _ = credit(raw, archive, programs, probes, spec)
    need(last == study.get(raw, "result464")["last"], "bad original")
    catalog = study.get(raw, "begin419b")
    cmds = catalog["args"]
    for typ, group in (
        ("role", cmds[:2] + [cmds[3], cmds[2]]),
        ("omission", cmds[:3]),
        ("flag", [cmds[0][:-1], *cmds[1:]]),
    ):
        reject(typ, partial(log.compiler_view, raw, {**catalog, "args": group}))
    for name in ("halt464.json", "halt464b.json"):
        bad = {**raw, name: encode({})}
        reject(name, partial(credit, bad, archive, programs, probes, spec))
    for label in ("binary", "origin", "order", "clock", "classification", "mask"):
        forged = deepcopy(archive)
        jobs = forged["steps"]
        if label == "binary":
            jobs[3]["binary"] = forged["resume"]["built"]["binary"]
        elif label == "origin":
            jobs[1]["freeze"] = jobs[0]["freeze"]
        elif label == "order":
            jobs[1], jobs[2] = jobs[2], jobs[1]
        elif label == "clock":
            jobs[4]["start"] = jobs[3]["start"]
        elif label == "classification":
            jobs[3]["diagnostic_only"] = False
        else:
            forged["diagnostic"]["freeze"]["study"]["blocked"] = []
        reject(label, partial(credit, raw, forged, programs, probes, spec))
    for k in veto.BLOCKED:
        (job,) = [
            x for x in archive["steps"] if x["arm"] == k and x["mode"] == "stress"
        ]
        p = programs[k]
        required = study.expected(spec, k, 4, "stress")[2]
        answer = study.tr.contract.marker(8)[1]
        head = study.tr.ptx.REPORT
        offset = study.tr.ptx.COUNTERS.index("leads")
        trail = study.unpack(job["trace"], p)
        data = list(head.unpack_from(trail))
        blocks = required["blocks"]
        need(
            required["leads"] == 7 * blocks and data[offset] == 3 * blocks,
            "wrong actor",
        )
        for forged in (0, 4, 7):
            data[offset] = forged * blocks
            changed = head.pack(*data) + trail[head.size :]
            new = {
                **job,
                "trace": study.pack(changed, p),
                "batch": sha(changed),
                "worker": {**job["worker"], "stdout": sha(answer + changed)},
            }
            reject(
                k + str(forged), partial(log.inspection, new, k, p, 4, "stress", spec)
            )
    need(len(tested) == 23, "unknown negative controls")
    return {
        "rejected": tested,
        "positive": last,
        "mutated_production": False,
        "diagnostic_allowed": False,
        "service": False,
    }
