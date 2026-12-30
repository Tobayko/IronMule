"""Independent entrance gate for the mixed two-path schedule."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_lanes502_gate as gate
from . import dream_lanes503_cuda as mix
from .dream_match import need

elf = mix.elf
screen = gate.screen
g = mix.g


def parse(text, meta, step, pin):
    need(
        type(text) is bytes
        and 0 < len(text) <= 1 << 20
        and sha(encode(step)) == pin
        and sha(text) == step["stdout"]
        and step["tag"] == "sass503ec"
        and step["stderr"] == sha(b"")
        and type(step["status"]) is int
        and step["status"] == 0
        and step["children"] == []
        and meta["section"] == mix.section()
        and meta["unit"] == mix.KEY,
        "foreign disassembly",
    )
    lines = text.splitlines(keepends=True)
    need(
        0 < meta["bytes"] <= 65536
        and meta["bytes"] % 16 == 0
        and len(lines) == meta["bytes"] // 8 + 1
        and lines[0] == elf.im.machine.HEAD.encode() + b"\n"
        and all(
            64 <= len(s) == len(lines[1]) <= 160 and s.endswith(b"*/\n")
            for s in lines[1:]
        ),
        "missing machine word",
    )
    return elf.short._extended(lines, meta)


def judge(rows, meta, prior, observed):
    need(
        sha(encode(prior)) == mix.PRIOR
        and sha(encode(observed) + b"\n") == prior["pins"]["census497.json"],
        "different inputs",
    )
    values = observed["observed"]
    need(
        meta["unit"] == mix.KEY
        and meta["section"] == mix.section()
        and len(rows) * 16 == meta["bytes"]
        and meta["code"] not in {p["code"] for p in values.values()},
        "not a new program",
    )
    points = screen.regions(rows)
    need(len(points) == 2, "incomplete reduction")
    programs = g.channels.corpus()
    stats = {k: meta[k] for k in ("code", "registers", "stack", "frame")}
    totals = Counter(op for _, op, _ in rows)
    stats.update(sites=len(rows), all_ops=dict(totals), loops={})
    donors = {"pair": "pge", "single": "pgc"}
    for kind, (first, last) in zip(donors, points, strict=True):
        donor = donors[kind]
        prediction = values[donor]["loops"][kind]
        part = rows[first : last + 1]
        tally = Counter(op for _, op, _ in part)
        sig, miss = screen.instructions(programs[donor], part)
        need(
            not miss
            and sig == prediction["delivery"]
            and tally == prediction["counts"]
            and len(part) == prediction["sites"]
            and part[-2] == ("@P0", "CALL.REL.NOINC", [hex((last + 1) * 16)])
            and part[-1] == ("", "BRA", [hex(first * 16)]),
            "different instruction mix",
        )
        stats["loops"][kind] = {
            "start": first,
            "end": last,
            "sites": len(part),
            "counts": dict(tally),
            "delivery": sig,
            "miss": miss,
        }
    need(
        totals[screen.SHUFFLE]
        == sum(b["counts"][screen.SHUFFLE] for b in stats["loops"].values()),
        "extra broadcast",
    )
    # evaluate() uses the mask for its forecast error only. Each mixed
    # delivery and the exact operation mix were bound independently above.
    trial, _ = screen.evaluate(programs["pge"], stats, values["pw0"])
    need(not trial.veto, "structural rejection")
    analysis = gate.audit(rows, stats)
    for k, item in analysis.items():
        need(
            not item["late"] and item["lead"] >= prior["shortlist"][k]["prior"],
            "header scheduling veto",
        )
    control = values["sgc"]
    old, _ = screen.evaluate(programs["sgc"], control, values["sw0"])
    checked = prior["all"]["sgc"]["single"]
    need(
        not old.veto
        and not checked["late"]
        and checked["lead"] >= prior["shortlist"]["single"]["prior"],
        "invalid control",
    )
    return {
        "observed": stats,
        "timing": analysis,
        "saved": list(trial.changes),
        "control": control["code"],
        "adopt": False,
        "device": False,
    }
