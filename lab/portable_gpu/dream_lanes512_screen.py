"""Verify isolated builds, vetoes and paired prequential comparisons.

One rejected compiler diagnostic leaves four monitored, uncredited events.
No stage invokes generated code during offline recovery.
"""

import json
from collections import Counter

from ironmule import warp_replay
from ironmule._experience_store import encode, sha

from . import dream_lanes495_cuda as g
from . import dream_lanes497_elf as elf
from . import dream_lanes497_gate as screen
from . import dream_lanes502_gate as gate
from . import dream_lanes503_check as assess
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack


def all_steps(raw):
    steps = {}

    def append(row):
        if type(row) is list:
            for x in row:
                append(x)
        if type(row) is dict:
            if "monitor" in row and "tag" in row:
                same(steps.setdefault(row["tag"], row), row)
            for x in row.values():
                append(x)

    for k in get(raw, "inventory512"):
        if k.endswith(".json"):
            append(json.loads(raw[k]))
    return steps


def workers(raw):
    monitors = get(raw, "monitors512")
    steps = all_steps(raw)
    withheld = {"scale495b0a" + str(i) for i in range(4)}
    need(
        len(steps) == 650
        and len(monitors) == 654
        and {k + ".monitor" for k in set(steps) | withheld} == set(monitors),
        "incomplete worker set",
    )
    times = Counter()
    for name, value in monitors.items():
        key = name[:-8]
        lines = value.splitlines()
        need(
            len(lines) == 2 and len(value) <= 4096 and value.endswith("\n"),
            "unframed monitor",
        )
        first, exit_ = [json.loads(line) for line in lines]
        need(
            type(first.get("child-pid")) is int and first["child-pid"] > 0,
            "unknown worker",
        )
        same(exit_, {"exit-code": 0})
        if key in withheld:
            continue
        row = steps[key]
        need(
            type(row["status"]) is int
            and row["status"] == 0
            and row["children"] == []
            and sha(value.encode("ascii")) == row["monitor"]
            and all(digest(row[k]) for k in ("argv", "stdout", "stderr"))
            and type(row["elapsed_ns"]) is int
            and row["elapsed_ns"] > 0,
            "invalid worker receipt",
        )
        times[key] = row["elapsed_ns"]
    builds = get(raw, "native512")
    parts = builds["parts"]
    arms = sorted({x[0] for x in parts})
    need(
        len(arms) == 13
        and len(parts) == 39
        and not builds["execute"]
        and builds["private"],
        "incorrect archive",
    )
    compile_ns = Counter()
    for name in arms:
        key = name + "a"
        data = get(raw, "built-" + key)
        need(
            not data["device_execution"] and len(data["stages"]) == 8, "invalid compile"
        )
        for i, row in enumerate(data["stages"]):
            tag = key + str(i)
            same(row, steps[tag])
            compile_ns[name] += times[tag]
        same([v[1] for v in parts if v[0] == name], ["object", "ptx", "cubin"])
        for arm, field, n, s in parts:
            if arm == name:
                need(
                    0 < n < (32 << 20) and s == data[field] and digest(s),
                    "wrong private component",
                )
    return {
        "bound": len(steps),
        "uncredited": sorted(withheld),
        "elapsed_ns": sum(times.values()),
        "compiler_units": len(arms),
        "compile_ns": sum(compile_ns.values()),
        "compilation": dict(compile_ns),
        "device": False,
    }


def matched(raw, workers):
    linked = get(raw, "linked497")
    sources = get(raw, "begin496")
    frozen = get(raw, "before497")
    after = get(raw, "complete497")
    need(
        frozen["proof"] == sha(encode(linked))
        and frozen["script"] == sha(raw["trace497.py"])
        and after["start"] == frozen["start"]
        and linked["order"] == frozen["order"]
        and after["count"] == 64
        and not sources["device"]
        and sources["toolchain"] == get(raw, "kit410")["digest"],
        "unverified screen",
    )
    for k, t in linked["cost"].items():
        need(t == workers["compilation"]["scale496" + k], "mismatched allocation")
    same(linked["order"], list(g.channels.corpus()))
    last = after["start"]
    result = {}
    runtime = {}
    skipped = Counter()
    checks = {}
    for arm, p in g.channels.corpus().items():
        proof = get(raw, "run497" + arm)
        step = proof["step"]
        meta = proof["image"]
        ticket = get(raw, "spent-asm497" + arm)
        same(proof["ticket"], ticket)
        need(
            sha(raw["run497" + arm + ".json"]) == after["receipts"][arm]
            and linked["actual"][arm] == meta["code"] == ticket["source"]
            and ticket["proof"] == sha(encode(meta))
            and last < ticket["start"] < proof["end"] <= after["end"]
            and 0 < step["elapsed_ns"] <= proof["end"] - ticket["start"],
            "unbound ordering",
        )
        last = proof["end"]
        src = unpack(raw["listing497" + arm + ".z"])
        decl = unpack(raw["declaration497" + arm + ".z"])
        need(
            sha(decl) == meta["entry"]
            and sources["entries"][arm]["name"] == g.symbol(p)
            and (
                arm not in g.CONTROLS or sha(src) == linked["controls"][arm]["listing"]
            ),
            "changed specialization",
        )
        decoded = elf.instructions(p, src, meta, step, proof["seal"])
        stats = screen.inspect(p, meta, decoded)
        checks[arm] = gate.audit(decoded, stats)
        for group in stats["loops"].values():
            skipped.update(group["miss"])
        result[arm] = stats
        runtime[arm] = step["elapsed_ns"]
    data = {
        "order": linked["order"],
        "monitor": runtime,
        "step": linked["cost"],
        "observed": result,
        "miss": dict(skipped),
    }
    same(data, get(raw, "census497"))
    return data, checks


def learn(raw, work):
    data, checks = matched(raw, work)
    candidate = get(raw, "decision502")
    before, labels = screen.panel(data["observed"])
    same(before, get(raw, "judge497"))
    strict = gate.refine(labels, checks)
    extra = {
        v.program.key: list(v.veto)
        for v, q in zip(strict, labels, strict=True)
        if v.veto != q.veto
    }
    need(
        set(extra) == {"sgb", "pgb", "pg9"}
        and all(
            set(a.veto) <= set(b.veto) for a, b in zip(labels, strict, strict=True)
        ),
        "relaxed gate",
    )
    same(candidate["extra"], extra)
    same(candidate["all"], checks)
    same(candidate["shortlist"], gate.choose(strict, checks))
    same(candidate["contrasts"], gate.effects(checks, data["observed"]))
    early = get(raw, "rejected501")
    for branch, name, path in (
        ("parent", "sgb", "single"),
        ("single", "pgb", "single"),
        ("pair", "pgb", "pair"),
    ):
        need(
            early["before"][branch]["delayed"] == 4 * checks[name][path]["late"],
            "wrong ordering witness",
        )
    reserve = max(data["step"].values()) + max(data["monitor"].values())
    same(warp_replay.compare(labels, reserve_ns=reserve), get(raw, "transfer497"))
    final = warp_replay.compare(strict, reserve_ns=reserve)
    same(final, get(raw, "replay502"))
    result = {}
    for side, row in final["sides"].items():
        scores = {
            method: {k: entry["benefit"] for k, entry in values["scores"].items()}
            for method, values in row["attempts"].items()
        }
        result[side] = {
            "best": row["oracle"],
            "scores": scores,
            "random": row["random"],
        }
    return {
        "outcomes": result,
        "extra": extra,
        "allowance_ns": reserve,
        "miss": data["miss"],
        "from": before["shortlist"],
        "to": candidate["shortlist"],
        "adopt": False,
        "independent_hardware": False,
        "service": None,
    }


def complete(raw, work):
    record = get(raw, "run503")
    step = record["step"]
    data = unpack(raw["listing503.z"])
    detail = assess.judge(
        assess.parse(data, record["image"], step, record["seal"]),
        record["image"],
        get(raw, "decision502"),
        get(raw, "census497"),
    )
    same(
        get(raw, "result503"),
        {
            "detail": detail,
            "build": work["compilation"]["scale503ec"],
            "step": step["elapsed_ns"],
            "assembly": sha(data),
            "issued": False,
            "performance": None,
        },
    )
    need(
        sha(unpack(raw["declaration503.z"])) == record["image"]["entry"],
        "wrong paired symbol",
    )
    result = {}
    for code, arms in (("498", ("sgb", "pgb")), ("504", ("sgc", "ec"))):
        receipt = get(raw, "final" + code)
        need(
            not receipt["device"]
            and not receipt["grant"]
            and receipt["performance"] is None
            and receipt["writer"] == get(raw, "root495")["writer"]
            and sum(receipt["vetoes"].values()) == 18,
            "improper receipt",
        )
        for arm in arms:
            unit = "full" + code + arm
            target = receipt["receipts"][arm]
            source = (
                record["image"] if arm == "ec" else get(raw, "run497" + arm)["image"]
            )
            for k in (
                "bytes",
                "code",
                "registers",
                "extent",
                "frame",
                "name",
                "parameters",
                "stack",
                "unit",
            ):
                same(target[k], source[k])
            need(
                target["specializations"] == 128
                and target["extent"] == 60
                and not target["frame"]
                and not target["executed"]
                and not target["service"]
                and sha(unpack(raw["declaration" + code + "-" + arm + ".z"]))
                == target["entry"]
                and target["image"] == get(raw, "built-" + unit + "a")["cubin"]
                and work["compilation"][unit] == receipt["ns"][arm],
                "different full unit",
            )
            result[arm] = {
                k: target[k] for k in ("bytes", "code", "registers", "specializations")
            }
    return {"full": result, "combined": detail["saved"], "vetoes": 36, "device": False}


def interventions(raw):
    results = {}
    for n, name, sites, bad in (
        ("500", "rejected501", 168, 14),
        ("506", "veto506", 152, 17),
    ):
        doc = get(raw, name)
        run = get(raw, "checked" + n)
        need(
            sha(encode(run)) == doc["seal"]
            and not doc["device"]
            and not doc["grant"]
            and doc["performance"] is None
            and all(min(x) > 0 for x in doc["interventions"].values())
            and sum(map(len, doc["interventions"].values())) == sites
            and len(doc["failures"]) == bad,
            "incomplete fault tests",
        )
        prior = 0
        if n == "500":
            prior = sum(
                get(raw, "result-fault499parent" + k)["elapsed_ns"]
                for k in ("index", "layout", "mask", "predicate", "rotate")
            )
        entry = get(raw, "before" + n)
        need(
            prior == entry["prior_ns"] and run["manifest"] == sha(encode(entry)),
            "unbound prior",
        )
        need(
            prior + sum(t["step"]["elapsed_ns"] for t in run["receipts"].values())
            == doc["elapsed_ns"],
            "omitted diagnostic",
        )
        results[n] = {
            "sites": sites,
            "malformed": bad,
            "words": doc["all_words"],
            "workers": len(run["receipts"]),
        }
    early = get(raw, "rejected501")
    need(
        early["original_failed"]
        and early["rejected"] == ["sgb", "pgb"]
        and not get(raw, "veto506")["failed_sensitivity"],
        "changed veto",
    )
    return results
