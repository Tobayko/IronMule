"""Replay a recorded host launch exactly against the matching locked control."""

import base64
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pipeline444_audit as original
from . import dream_slots461_receipts as audit
from .dream_match import need

gen = audit.gen
get = audit.get
same = audit.same
route = original.route


def material(raw):
    need(
        sha(raw["dispatch444.z"]) == audit.build.root.PINS["dispatch444.z"],
        "unverified control",
    )
    baseline = original.expand(raw)
    fixture = get(baseline, "fixture")
    api = get(baseline, "api")
    design = route.selector(raw)
    same(get(baseline, "freeze")["protocol"]["design"], design)
    recipe = route.recipes(raw)
    return (
        baseline,
        recipe,
        {
            "selector": design,
            "fixture": fixture["object"],
            "recorder": api["object"],
            "route": sha(Path(__file__).read_bytes()),
            "source": sha(raw["dispatch444.z"]),
            "objects": sha(raw["attest461.json"]),
            "cases": sha(encode(list(route.cases()))),
            "order": list(gen.ARMS),
            "driver": False,
            "service": False,
            "measurement": False,
        },
    )


def inspect(raw, baseline, arm, text):
    name = gen.symbol(arm)[6:]
    previous = gen.ancestor(arm)
    rule = gen.path(arm)
    witness = audit.unpack(baseline[previous + ".z"])
    expected = route.inspect(raw, previous, witness)
    need(
        type(text) is bytes
        and text.endswith(b"\n")
        and len(text) <= 1 << 20
        and witness.count(expected["symbol"].encode()) == expected["specialized"] == 273
        and expected["calls"] == 715
        and expected["width"] == 8
        and expected["space"] == rule.allocation,
        "invalid launch",
    )
    known = witness.replace(expected["symbol"].encode(), name.encode())
    need(
        text == known and text.count(name.encode()) == 273, "changed control or stream"
    )
    # Check every column by the specification again. A symbol alone is insufficient.
    basic = route.standard(raw)
    for (n, test), line in zip(
        route.cases(), text.decode("ascii").splitlines(), strict=True
    ):
        auto, width, grid, yes = route.planned(n, test, 8)
        entry = name if yes else basic[width]
        space = rule.allocation if yes else (40992 if width == 8 else 42048)
        fields = (
            n,
            test,
            auto,
            width,
            grid,
            129,
            grid,
            8,
            1,
            32,
            8,
            1,
            space,
            int(test == 27),
            entry,
        )
        need(line == " ".join(map(str, fields)), "route disagrees with specification")
    return {
        "calls": 715,
        "specialized": 273,
        "fallback": 442,
        "width": 8,
        "space": rule.allocation,
        "symbol": name,
        "prior": sha(witness),
        "digest": sha(text),
        "actual_device": False,
        "service_qualification": False,
    }


def counter(raw, baseline, k, text):
    lines = text.splitlines(keepends=True)
    found = 0
    cases = list(route.cases())
    # Target a working path, an ordinary fallback, two faults, and a stream switch.
    for case in ((55, 0), (298, 0), (110, 23), (26, 26), (55, 27)):
        pos = cases.index(case)
        row = lines[pos].split()
        for field in (1, 3, 6, 9, 12, 13, 14):
            copy = row.copy()
            copy[field] = b"x" if field == 14 else str(int(copy[field]) + 1).encode()
            bad = lines[:pos] + [b" ".join(copy) + b"\n"] + lines[pos + 1 :]
            try:
                inspect(raw, baseline, k, b"".join(bad))
            except ValueError:
                found += 1
            else:
                raise ValueError("unverified dispatch field")
    return found


PLAN = "bcefb648806244970478a8890846adcfc3d73261b8f2497e776996388168f8bd"
INITIAL = "6994653f0e25c7aaa0035116e16d4faaf2f07177aa09f649ba80c1a280d666d3"


def observer(raw):
    need(
        sha(raw["protocol462b.md"]) == PLAN
        and sha(raw["observer_draft.py"]) == INITIAL,
        "unrecognized fixture repair",
    )
    _, source = route.program(raw)
    old = 'check(standard || std::strstr(symbol,"im_pipe440_") || std::strstr(symbol,"im_warp433_"));'
    symbols = [gen.symbol(k)[6:] for k in gen.ARMS]
    selectors = [*symbols, *route.standard(raw).values()]
    need(
        len(set(selectors)) == 18
        and all(
            k.isascii() and k.replace("_", "").isalnum() and k.startswith("_Z")
            for k in selectors
        ),
        "unknown symbol",
    )
    need(
        all(
            "im_pipe440_" not in k and "im_warp433_" not in k and "im_slots459_" in k
            for k in symbols
        ),
        "unexpected kernel prefix",
    )
    terms = [f'std::strcmp(symbol,"{name}")==0' for name in selectors]
    return gen.once(
        source.decode("ascii"), old, "check(" + " ||\n          ".join(terms) + ");"
    ).encode("ascii")


def interruption(raw, spec):
    docs = json.loads(raw["broken462.json"])
    old = docs["registered"]
    prior = spec | {"route": INITIAL}
    audit.same(old["contract"], prior)
    audit.same(old["source"], sha(raw["route462.py"]))
    need(
        b"KeyError: 'object'" in raw["route462.err"]
        and b"unclean exit" in raw["dispatch462.err"]
        and b"assert previous" in raw["route462.err"]
        and docs["preliminary"]["time"] < old["time"],
        "unresolved preflight",
    )
    seen = set()
    for tag, code in (("linkpj8p0", 0), ("gopj8p0", 96)):
        a, b = docs["monitors"][tag].splitlines()
        start = json.loads(a)
        need(
            start["child-pid"] not in seen
            and len(set(start.values())) == 7
            and all(audit.index(v) for v in start.values())
            and json.loads(b) == {"exit-code": code},
            "missing failed attempt",
        )
        seen.add(start["child-pid"])
    return old["time"]


def replay(raw):
    base, args, spec = material(raw)
    data = json.loads(audit.text(raw["dispatch462.z"], 1 << 20))
    docs = {k: base64.b64decode(v, validate=True) for k, v in data.items()}
    names = {"registry.json", "compiled.json", "rec4620.monitor", "rec4621.monitor"}
    for k in gen.ARMS:
        names.update(
            [
                k + ".z",
                "link" + k + ".monitor",
                "go" + k + ".monitor",
                "record-" + k + ".json",
            ]
        )
    need(set(docs) == names, "incomplete dispatch")
    control = get(docs, "registry")
    audit.same(
        control,
        {
            "source": sha(raw["connect462.py"]),
            "contract": spec,
            "time": control["time"],
            "protocol": PLAN,
            "observer": sha(observer(raw)),
            "halted": sha(raw["broken462.json"]),
        },
    )
    observed = get(raw, "attest461")
    need(
        audit.index(control["time"])
        and observed["ledger"]["last"] < interruption(raw, spec) < control["time"],
        "premature registration",
    )
    ledger = original.Ledger(docs, control["time"])
    compiled = get(docs, "compiled")
    need(
        audit.digest(compiled["object"])
        and audit.digest(compiled["assembly"])
        and compiled["object"] != spec["recorder"]
        and compiled["source"] == control["observer"]
        and len(compiled["steps"]) == len(args["recorder"]) == 2,
        "observer mismatch",
    )
    for pos, event in enumerate(compiled["steps"]):
        ledger.check(event, "rec462" + str(pos), args["recorder"][pos])
    rows = {}
    count = 0
    for key in gen.ARMS:
        job = get(docs, "record-" + key)
        transcript = audit.unpack(docs[key + ".z"])
        need(
            job["object"] == observed["builds"][key]["object"]
            and job["recorder"] == compiled["object"]
            and audit.digest(job["binary"])
            and job["device"] is False,
            "unknown linked input",
        )
        ledger.check(job["link"], "link" + key, args["link"])
        ledger.check(job["probe"], "go" + key, args["probe"], transcript)
        rows[key] = inspect(raw, base, key, transcript)
        count += counter(raw, base, key, transcript)
    need(
        len(ledger.elapsed) == len(ledger.workers) == 34
        and set(ledger.monitors) == set(ledger.elapsed),
        "unmatched child",
    )
    return {
        "rows": rows,
        "calls": sum(t["calls"] for t in rows.values()),
        "specialized": sum(t["specialized"] for t in rows.values()),
        "fallback": sum(t["fallback"] for t in rows.values()),
        "rejected": count,
        "checks": len(ledger.elapsed),
        "observer": compiled["object"],
        "failed_probe": 96,
        "last": ledger.last,
        "duration": sum(ledger.elapsed.values()),
        "gpu": False,
        "activate": False,
        "g2": False,
    }
