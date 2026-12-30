"""Verify diagnostics following fully checked output samples in the PTX stream."""

import json
import re
import struct
from functools import lru_cache
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_fragments474_resume as resume
from .dream_match import need

old = resume.old
proof, gen, controls, result = old.proof, old.gen, old.controls, old.result
same, get = old.same, old.get
OUT, SITES, EXE, cases, extension = (
    resume.OUT,
    resume.SITES,
    resume.EXE,
    resume.cases,
    resume.extension,
)
PART = "b72f46e7563a104ddbd55d3c301f5de0ddba49f3653c7f7ad08d3b00fba116e1"
LENGTH = 15 * 1024 * 4


def recovery(raw, amend, stop):
    pins = {
        "stream474.md": "1e4137e3bb54279ab15fb6d16c1265d508008532c48081a8496e1aa407a2dab6",
        "resume474.py": "4bcc2ef5045e2f8467d282d2579e4a7222603509c56cd7b2f87ea5786ed478d0",
        "resume474.err": "89defd590a7d15272e47eec250524097cb16b50f81c1ca96666847b8e90c618a",
        "resume474.log": "7a8c36123b3f79f96309fcc40b0ca68435bedb1418d15edca14986bd39c2e4e7",
    }
    seal = sha(encode(amend) + b"\n")
    receipt = sha(encode({k: v for k, v in stop.items() if k != "diagnostic"}) + b"\n")
    need(
        seal == "149a53053c18da7f86f8f71d83b8fa9c91296d97fbac53905025729c1f29be9b"
        and receipt
        == "f06860fd9a9754ca5532aca9bb15ecfd14ecb570050e31f67b5233a80b8053f3"
        and sha(Path(resume.__file__).read_bytes())
        == "a7841fabd9951d25a1d87b0c5505ef2dbfd0df62a7570f3d44bd827f0a262978"
        and all(sha(raw[k]) == p for k, p in pins.items()),
        "changed PTX stream history",
    )
    return {
        "plan": pins,
        "prepared": seal,
        "observed": receipt,
        "start": 17,
        "runner": sha(raw["resume474b.py"]),
        "reader": sha(Path(__file__).read_bytes()),
    }


@lru_cache(maxsize=1)
def samples():
    # Accumulate signed integer products. Cache repeats every 15 rows.
    out = bytearray()
    for i in range(24):
        live = i % 8 + 1
        for j in range((7 - 3 * i) % 16 + 1):
            col = (j if j < 8 else j - 8 + 1 + i % max(1, live - 1)) % live
            vals = [
                sum(
                    4
                    * (
                        32
                        * ((11 * r + 3 * (k // 2) + 4 * i) % 15 + 1)
                        * ((col + 5 * k + 7 * i) % 17 - 8)
                        - 1
                    )
                    for k in range(16)
                )
                for r in range(15)
            ]
            out += struct.pack("<1024f", *(vals * 69)[:1024])
    return bytes(out)


def observation(record, ref, program, arm, idx, mode):
    if mode and mode.startswith("active"):
        pc = int(mode[6:])
        need(
            pc in SITES
            and mode == "active" + str(pc)
            and arm == resume.ARM
            and idx == 0,
            "wrong probe",
        )
        n = 3 if pc >= 1327 else 0
        data = samples()
        need(
            sha(data) == ref["arithmetic"]
            and sum(ref["columns"][:n]) * 4096 == (LENGTH if n else 0),
            "changed marker",
        )
        diag = record["diagnostic"].encode("ascii")
        need(
            len(diag) < 256
            and re.fullmatch(
                rb"rejected output-route sample=%d cta=0 pc=%d t=252 line=[0-9]{4}\n"
                % (n, pc),
                diag,
            )
            is not None,
            "wrong site",
        )
        stream = data[: LENGTH if n else 0] + diag
        need(
            record["size"] == len(stream)
            and sha(stream) == record["worker"]["stdout"]
            and (pc != 1327 or sha(stream) == PART),
            "stream mismatch",
        )
        return {
            "error": "output-route",
            "arithmetic": False,
            "verified_prefix": len(stream) - len(diag),
            "pc": pc,
        }
    return resume.observation(record, ref, program, arm, idx, mode)


def replay(raw):
    docs = json.loads(proof.text(raw["attest474.z"], 2 << 20))
    need(type(docs) is dict, "invalid receipt table")
    programs, negative, desc = old.plan(raw)
    freeze = docs["freeze"]
    same(freeze["design"], desc)
    last = get(raw, "attest473")["last"]
    need(proof.index(freeze["t"]) and last < freeze["t"], "overlapping studies")
    ledger = controls.Ledger(
        {k + ".monitor": v.encode("ascii") for k, v in docs["monitors"].items()}
    )
    steps = docs["steps"]
    need(len(steps) >= 10 and steps[9]["tag"] == "negoutput", "lost first failure")
    negative, change = extension(raw, freeze, programs, negative, steps[0], steps[9])
    amend = docs["amendment"]
    same(amend["change"], change)
    need(
        proof.index(amend["time"])
        and steps[9]["end"] < amend["time"] < steps[10]["start"],
        "unbound restart",
    )
    stream = docs["framing"]
    same(stream["change"], recovery(raw, amend, steps[16]))
    need(
        proof.index(stream["time"])
        and steps[16]["end"] < stream["time"] < steps[17]["start"],
        "unbound restart",
    )
    fixed = sha(encode(freeze))
    order = list(cases(programs, negative))
    reps = desc["representatives"]
    distinct = len(set(reps.values()))
    expected = 18 + 4 * distinct
    need(len(steps) == len(order) == expected, "missing check")
    markers = {}
    losses = {}
    observed = {k: [] for k in gen.ARMS}
    last = freeze["t"]
    for entry, (tag, arm, index, code, mode) in zip(steps, order, strict=True):
        if tag == "negrounding":
            fixed = sha(encode(amend))
        if tag == "negactive1344":
            fixed = sha(encode(stream))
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
        elif mode == "output":
            need(
                verdict["inactive"] and job["stdout"] == steps[0]["worker"]["stdout"],
                "lost missed control",
            )
        elif mode:
            if mode != "drain" and not mode.startswith("active"):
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
        and len(losses) == 13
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
        "missed_negative": {"pc": 1125, "observed": OUT, "active": False},
        "new_controls": list(SITES),
        "resume_receipts": [10, 17],
        "checked_partial_bytes": 2 * LENGTH,
        "original_workers_resumed": 68,
        "repeated_successes": 0,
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
