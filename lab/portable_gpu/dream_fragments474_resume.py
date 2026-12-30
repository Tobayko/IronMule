"""Bind the retained V474 inactive-store miss and cover all four active stores."""

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_fragments474_checks as old
from .dream_match import need

proof, gen, controls, result = old.proof, old.gen, old.controls, old.result
ir, same, get = old.ir, old.same, old.get
EXE = old.EXE
ARM = "dj16p0"
PREFIX = "cb9806c31b56a3b68b9a367605212aedd5c9f015ee7dbc9bee45dab9c6419fc5"
OLD = "daa3b63e4b815a5df8442c444becb0ad5ccd9b29aac7ca1dd138c9c69a118b6a"
PLAN = "26610d5e390ce6cd16366823090a31d9585eb3f642757da6a71959c68d6298e7"
OUT = "61cc7fdfe4bb59e282dd5fcdfd57648e41be09f219d97e492437f717e4036696"
SITES = (1166, 1183, 1327, 1344)


def extension(raw, freeze, programs, negative, marker, miss):
    need(
        sha(raw["repair474.md"]) == PLAN
        and sha(encode(freeze) + b"\n") == PREFIX
        and sha(Path(old.__file__).read_bytes()) == OLD
        and sha(raw["numeric474.log"])
        == "74f396bf5b19bbd318fe6c7e6b43c4b3b3ad80f50e0509a68e2294e7cb80b4e7",
        "different failed run",
    )
    p = programs[ARM]
    need(
        sha(encode(marker) + b"\n")
        == "bfebf5cb2beb6c5743b10031bf8bf9433cdc0e3934390e1ba0de3af554769e71"
        and sha(encode(miss) + b"\n")
        == "13bda91916d9827ca10fade852c28d6996f64cfa840452a79031f9eb934b79dc"
        and marker["worker"]["stdout"] == miss["worker"]["stdout"] == OUT
        and marker["size"] == miss["size"] == 803560
        and marker["arm"] == miss["arm"] == ARM
        and miss["mode"] == "output",
        "missing inactive mutation",
    )
    bitmap = result.REPORT.unpack(bytes.fromhex(marker["trailer"]))[-1]
    mask = int.from_bytes(bitmap, "little")
    sites = tuple(i for i, op in enumerate(p.ops) if op == "Store" and mask >> i & 1)
    first = negative["output"][1]["pc"]
    need(
        first == 1125
        and p.ops[first] == "Store"
        and not mask >> first & 1
        and sites == SITES,
        "different store path",
    )
    data = {}
    for i in sites:
        base = ir.HEADER.size + 8 * len(p.values) + ir.INST.size * i
        row = list(ir.INST.unpack_from(p.code, base))
        row[-1] += 4
        changed = p.code[:base] + ir.INST.pack(*row) + p.code[base + ir.INST.size :]
        need(len(changed) == len(p.code) and changed != p.code, "no change")
        data["active" + str(i)] = (
            ARM,
            {"pc": i, "reason": "output-route", "sha256": sha(changed)},
            changed,
        )
    order = {**negative, **data}
    need(len(order) == len({v[2] for v in order.values()}) == 14, "repeated control")
    fix = {
        "plan": PLAN,
        "prefix": PREFIX,
        "marker": OUT,
        "reader": sha(Path(__file__).read_bytes()),
        "runner": sha(raw["resume474.py"]),
        "inactive": first,
        "sites": list(sites),
        "probes": {k: x[1] for k, x in data.items()},
    }
    return order, fix


def cases(programs, negative):
    return old.cases(programs, negative)


def observation(record, ref, program, arm, idx, mode):
    if mode == "output":
        need(record["worker"]["stdout"] == OUT, "changed inactive mutation")
        return {"error": None, "inactive": True, "forecast_exact": False}
    verdict = old.observation(record, ref, program, arm, idx, mode)
    if mode and mode.startswith("active"):
        need(
            verdict["error"] in ("store", "output-route"),
            "unexplained output rejection",
        )
    return verdict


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
